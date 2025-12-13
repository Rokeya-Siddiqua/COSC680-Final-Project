import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import pickle
import shutil
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Reshape, UpSampling2D, Concatenate
from tensorflow.keras import models, layers # For defining segmentation models
from tensorflow.keras import backend as K

app = Flask(__name__)

# --- GLOBAL CONFIGURATION ---
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- CBIR CONFIGURATION ---
CNN_FIXED_FILE = "cnn_features_local_fixed.pkl"
AE_FIXED_FILE = "ae_features_local_fixed.pkl"
AE_WEIGHTS_FILE = "ae_weights_latent64.weights.h5" 
AE_IMAGE_SIZE = (64, 64) 
AE_LATENT_DIM = 64

# --- SEGMENTATION CONFIGURATION ---
SEG_IMAGE_SIZE = (128, 128)
SEG_AE_FILE = "segmentation_ae.h5"
SEG_UNET_BCE_FILE = "segmentation_unet_bce.h5"
SEG_UNET_JACCARD_FILE = "segmentation_unet_jaccard.h5"


# --- CUSTOM SEGMENTATION FUNCTIONS (Required for Keras loading) ---

def jaccard_loss(y_true, y_pred, smooth=1e-7):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return 1.0 - (intersection + smooth) / (union + smooth)

def dice_coef(y_true, y_pred, smooth=1e-7):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

# Define custom objects needed for loading segmentation models
CUSTOM_OBJECTS = {
    "jaccard_loss": jaccard_loss,
    "dice_coef": dice_coef,
    "MeanIoU": tf.keras.metrics.MeanIoU # MeanIoU may be necessary depending on saving method
}


# --- MODEL ARCHITECTURES (Required for AE weights loading) ---

# AE Encoder for CBIR (64x64 input, 64 latent dim)
def define_cbir_ae_encoder(img_shape=(64,64,3), latent_dim=64):
    inp = Input(shape=img_shape)
    x = Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = MaxPooling2D(2, padding="same")(x)
    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = MaxPooling2D(2, padding="same")(x)
    x = Conv2D(128, 3, activation="relu", padding="same")(x)
    x = MaxPooling2D(2, padding="same")(x)
    x = Flatten()(x)
    latent_vector = Dense(latent_dim, name="latent")(x) 
    encoder = Model(inputs=inp, outputs=latent_vector, name=f"encoder_{latent_dim}")
    return encoder

# Autoencoder for Segmentation (128x128 input, 1 output channel)
def build_autoencoder(input_shape=SEG_IMAGE_SIZE + (3,)):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D(2)(x) 
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2)(x) 
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2)(x) 
    x = layers.Conv2D(16, 3, padding='same', activation='relu')(x) 
    x = layers.UpSampling2D(2)(x) 
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x) 
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x) 
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(x)
    model = models.Model(inputs, outputs, name="autoencoder_seg")
    return model

# U-Net Helper Block
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
    return x

# U-Net for Segmentation
def build_unet(input_shape=SEG_IMAGE_SIZE + (3,), base_filters=32):
    inputs = layers.Input(shape=input_shape)
    # Contracting path (c1-c4)
    c1 = conv_block(inputs, base_filters)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    c2 = conv_block(p1, base_filters*2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    c3 = conv_block(p2, base_filters*4)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    c4 = conv_block(p3, base_filters*8)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    # Bottleneck
    b = conv_block(p4, base_filters*16)
    # Expanding path (u4-u1)
    u4 = layers.UpSampling2D((2,2))(b)
    u4 = layers.Concatenate()([u4, c4])
    c5 = conv_block(u4, base_filters*8)
    u3 = layers.UpSampling2D((2,2))(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = conv_block(u3, base_filters*4)
    u2 = layers.UpSampling2D((2,2))(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = conv_block(u2, base_filters*2)
    u1 = layers.UpSampling2D((2,2))(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = conv_block(u1, base_filters)
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c8)
    model = models.Model(inputs, outputs, name="unet")
    return model

# --- LOAD FEATURE DATABASES ---
try:
    # 1. Load CNN features 
    with open(CNN_FIXED_FILE, "rb") as f:
        cnn_db = pickle.load(f)
    cnn_db_feats = np.array(cnn_db["cnn_deep_feats_db"]) 
    db_paths = np.array(cnn_db["train_paths"]) 

    # 2. Load AE features 
    with open(AE_FIXED_FILE, "rb") as f:
        ae_db = pickle.load(f)
    ae_db_feats = np.array(ae_db["latent_db"]) 
    
except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Required feature file not found: {e.filename}")
    exit() 

# --- MODEL SETUP ---

# 1. CNN Feature Extractor
base_cnn = ResNet50(weights="imagenet", include_top=False, pooling='avg') 
cnn_feature_extractor = Model(inputs=base_cnn.input, outputs=base_cnn.output)

# 2. CBIR AE Encoder Setup
try:
    ae_encoder = define_cbir_ae_encoder(latent_dim=AE_LATENT_DIM)
    ae_encoder.load_weights(AE_WEIGHTS_FILE) 
    print(f"CBIR AE Encoder loaded successfully.")
    CBIR_AE_LOADED = True
except Exception as e:
    ae_encoder = None
    CBIR_AE_LOADED = False
    print(f"WARNING: Could not load CBIR AE weights. Error: {e}")

# 3. Segmentation Models Setup
SEG_MODELS = {}
try:
    # Load Autoencoder (Baseline)
    SEG_MODELS["AE"] = load_model(SEG_AE_FILE, custom_objects=CUSTOM_OBJECTS, compile=False)
    
    # Load U-Net BCE
    SEG_MODELS["UNET_BCE"] = load_model(SEG_UNET_BCE_FILE, custom_objects=CUSTOM_OBJECTS, compile=False)
    
    # Load U-Net Jaccard
    SEG_MODELS["UNET_JACCARD"] = load_model(SEG_UNET_JACCARD_FILE, custom_objects=CUSTOM_OBJECTS, compile=False)
    
    print("All Segmentation Models loaded successfully.")
    SEG_LOADED = True
except Exception as e:
    SEG_MODELS = {}
    SEG_LOADED = False
    print(f"WARNING: Could not load one or more Segmentation models. Error: {e}")


# --- CBIR HELPER FUNCTIONS ---

def extract_cnn_feature(img_path):
    """Extracts deep (avg_pool) CNN features (2048-dim) from a query image."""
    img = image.load_img(img_path, target_size=(224,224)) 
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feat = cnn_feature_extractor.predict(img, verbose=0).reshape(-1) 
    return feat

def extract_ae_feature(img_path):
    """Extracts CBIR AE latent features (64-dim) from a query image."""
    if not CBIR_AE_LOADED:
        return np.zeros(AE_LATENT_DIM)
        
    img = image.load_img(img_path, target_size=AE_IMAGE_SIZE) 
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    feat = ae_encoder.predict(img, verbose=0).reshape(-1)
    return feat


def retrieve_similar_cnn(query_feat, k=5):
    """Retrieves top-k images using CNN features (L2/Euclidean distance)."""
    dists = np.linalg.norm(cnn_db_feats - query_feat, axis=1)
    idx = np.argsort(dists)[:k]
    return db_paths[idx]

def retrieve_similar_ae(query_feat, k=5):
    """Retrieves top-k images using AE features (L2/Euclidean distance)."""
    dists = np.linalg.norm(ae_db_feats - query_feat, axis=1)
    idx = np.argsort(dists)[:k]
    return db_paths[idx] 


# --- SEGMENTATION HELPER FUNCTION ---

# --- SEGMENTATION HELPER FUNCTION (Modified for float32 consistency) ---

def segment_image(img_path, model_name, threshold=0.5):
    """
    Performs segmentation on an image using the specified model.
    Returns the predicted mask as an image path.
    """
    if not SEG_LOADED or model_name not in SEG_MODELS:
        return None, "Error: Segmentation model not loaded or invalid name."

    model = SEG_MODELS[model_name]
    
    try:
        # 1. Load and Preprocess Image
        img = image.load_img(img_path, target_size=SEG_IMAGE_SIZE) 
        img_array = image.img_to_array(img)
        
        # *** CRITICAL FIX: Explicitly cast to float32 ***
        img_array = img_array.astype(np.float32) / 255.0 # Normalize and enforce type
        
        img_array = np.expand_dims(img_array, axis=0)
        
        # 2. Predict Mask
        prediction = model.predict(img_array, verbose=0)[0] 
        
        # 3. Threshold and Convert to Image
        # Check if the output shape is correct before proceeding
        if prediction.ndim != 3 or prediction.shape[-1] != 1:
            raise ValueError(f"Model output shape {prediction.shape} is unexpected.")
            
        binary_mask = (prediction > threshold).astype(np.uint8) * 255 
        mask_image = binary_mask.squeeze()
        
        # 4. Save the Mask
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        mask_filename = f"mask_{model_name}_{base_name}.png"
        mask_filepath = os.path.join(UPLOAD_FOLDER, mask_filename)
        
        # Save the mask using OpenCV 
        cv2.imwrite(mask_filepath, mask_image)
        
        # 5. Prepare Web URL
        web_url = mask_filepath.replace(os.path.sep, '/')
        return web_url, None

    except Exception as e:
        # If any error occurs, log it and return a message
        print(f"\n--- SEGMENTATION RUNTIME ERROR ---")
        print(f"Model: {model_name}, Error: {e}")
        # Use the specific error class name for better debugging
        return None, f"Prediction error: {e.__class__.__name__}. Check console for details."

# --- GENERAL HELPER FUNCTION ---

def copy_results_to_static(db_file_paths, prefix):
    """Copies retrieved images to the static folder and returns web URLs (using '/' separators)."""
    web_result_paths = []
    for i, db_sys_path in enumerate(db_file_paths):
        base_name = os.path.basename(db_sys_path)
        static_filename = f"{prefix}_{i}_{base_name}"
        static_filepath = os.path.join(UPLOAD_FOLDER, static_filename)
        
        try:
            shutil.copyfile(db_sys_path, static_filepath)
            # Convert path separators to forward slashes for the web URL
            web_url = os.path.join(UPLOAD_FOLDER, static_filename).replace(os.path.sep, '/')
            web_result_paths.append(web_url)
        except FileNotFoundError:
            print(f"CRITICAL ERROR: DB file not found at {db_sys_path}")
            web_result_paths.append("static/image_not_found.png")
    return web_result_paths


# --- FLASK ROUTES ---

@app.route("/", methods=["GET"])
def home():
    """Provides a menu page to choose between CBIR and Segmentation."""
    return render_template("home.html") # You may need to create a simple home.html menu

# --- CBIR ROUTE ---
@app.route("/cbir", methods=["GET", "POST"])
def cbir_index():
    if request.method == "POST":
        file = request.files["image"]
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # 1. Extract features for uploaded image
        q_feat_cnn = extract_cnn_feature(filepath)
        q_feat_ae = extract_ae_feature(filepath)

        # 2. Retrieve top-5 similar images for both methods
        cnn_db_paths = retrieve_similar_cnn(q_feat_cnn, k=5)
        
        if CBIR_AE_LOADED:
             ae_db_paths = retrieve_similar_ae(q_feat_ae, k=5)
        else:
             print("CBIR AE model failed to load. Using CNN result as placeholder for AE.")
             ae_db_paths = cnn_db_paths 

        # 3. Copy retrieved files to static folder and get web URLs
        cnn_web_paths = copy_results_to_static(cnn_db_paths, "cnn")
        ae_web_paths = copy_results_to_static(ae_db_paths, "ae")

        # FIX: Convert path separators for the query image URL
        query_image_web_path = filepath.replace(os.path.sep, '/')
        
        return render_template("cbir_results.html",
                               query_image=query_image_web_path,
                               cnn_results=cnn_web_paths,
                               ae_results=ae_web_paths)

    return render_template("cbir_index.html") # You may need to create cbir_index.html

# --- SEGMENTATION ROUTE ---
# --- FLASK ROUTES in app.py ---

@app.route("/segment", methods=["GET", "POST"])
def segment_index():
    if request.method == "POST":
        # 1. Handle file upload (KEEP THIS BLOCK)
        # ... (file upload logic, path saving, etc.) ...
        file = request.files["image"]
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        query_image_web_path = filepath.replace(os.path.sep, '/')
        
        # 2. RUN ALL THREE MODELS (No need to read from request.form)
        
        # Now, call the segmentation function for all three models directly:
        ae_mask_url, ae_error = segment_image(filepath, "AE")
        unet_bce_mask_url, unet_bce_error = segment_image(filepath, "UNET_BCE")
        unet_jaccard_mask_url, unet_jaccard_error = segment_image(filepath, "UNET_JACCARD")

        # 3. Render the comparison page (KEEP THIS BLOCK)
        return render_template("segment_results.html",
                               query_image=query_image_web_path,
                               ae_mask=ae_mask_url,
                               unet_bce_mask=unet_bce_mask_url,
                               unet_jaccard_mask=unet_jaccard_mask_url,
                               error_messages={
                                   "AE": ae_error, "UNET_BCE": unet_bce_error, "UNET_JACCARD": unet_jaccard_error
                               })

    return render_template("segment_index.html")


if __name__ == "__main__":
    app.run(debug=True)