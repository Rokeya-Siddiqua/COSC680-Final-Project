import os
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import pickle
import shutil
# Import all required Keras components for model definition and loading
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Reshape, UpSampling2D # Added for AE architecture definition
import cv2 

app = Flask(__name__)

# folders
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- CONFIGURATION FILES ---
CNN_FIXED_FILE = "cnn_features_local_fixed.pkl"
AE_FIXED_FILE = "ae_features_local_fixed.pkl"
AE_WEIGHTS_FILE = "ae_weights_latent64.weights.h5" 
# AE image input size from training script
AE_IMAGE_SIZE = (64, 64) 
AE_LATENT_DIM = 64

# --- MODEL DEFINITION (Derived from your training code) ---

def define_ae_encoder_model(img_shape=(64,64,3), latent_dim=64):
    """
    Defines the exact Autoencoder Encoder architecture based on your training script.
    
    This function creates the Encoder model structure, which will then load the weights.
    """
    inp = Input(shape=img_shape)
    # Encoder
    x = Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = MaxPooling2D(2, padding="same")(x)   # 32x32
    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = MaxPooling2D(2, padding="same")(x)   # 16x16
    x = Conv2D(128, 3, activation="relu", padding="same")(x)
    x = MaxPooling2D(2, padding="same")(x)   # 8x8
    
    # Flatten + latent
    x = Flatten()(x)
    # NOTE: The name="latent" is crucial as it matches the layer name used in the training script
    latent_vector = Dense(latent_dim, name="latent")(x) 

    # We only need the encoder part for feature extraction
    encoder = Model(inputs=inp, outputs=latent_vector, name=f"encoder_{latent_dim}")
    return encoder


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
    ae_db_feats = np.array(ae_db["latent_db"]) # Corrected key
    
except FileNotFoundError as e:
    print(f"\nFATAL ERROR: Required file not found: {e.filename}")
    print("Ensure the path fixing script was run successfully and all files are present.")
    exit() 

# --- MODEL SETUP ---

# 1. CNN Feature Extractor
base_cnn = ResNet50(weights="imagenet", include_top=False, pooling='avg') 
cnn_feature_extractor = Model(inputs=base_cnn.input, outputs=base_cnn.output)

# 2. AE Encoder Model Setup
try:
    # Define the empty encoder architecture (64x64 input, 64 latent dim)
    ae_encoder = define_ae_encoder_model(latent_dim=AE_LATENT_DIM)
    
    # Load the pre-trained weights into the defined architecture
    ae_encoder.load_weights(AE_WEIGHTS_FILE) 
    print(f"AE Encoder Model and weights loaded successfully from {AE_WEIGHTS_FILE}.")
    AE_MODEL_LOADED = True
except Exception as e:
    ae_encoder = None
    AE_MODEL_LOADED = False
    print(f"FATAL WARNING: Could not load AE model/weights. AE retrieval will use dummy feature. Error: {e}")


# --- HELPER FUNCTIONS ---

def extract_cnn_feature(img_path):
    """Extracts deep (avg_pool) CNN features (2048-dim) from a query image."""
    # NOTE: ResNet requires 224x224 input
    img = image.load_img(img_path, target_size=(224,224)) 
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feat = cnn_feature_extractor.predict(img, verbose=0).reshape(-1) 
    return feat

def extract_ae_feature(img_path):
    """Extracts AE latent features (64-dim) from a query image."""
    if not AE_MODEL_LOADED:
        return np.zeros(AE_LATENT_DIM) # Returns dummy vector if model loading failed
        
    # NOTE: AE model requires 64x64 input
    img = image.load_img(img_path, target_size=AE_IMAGE_SIZE) 
    img = image.img_to_array(img)
    img = img / 255.0 # Preprocess: normalize image to 0-1 range (as done in training)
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

def copy_results_to_static(db_file_paths, prefix):
    """Copies retrieved images to the static folder and returns web URLs (using '/' separators)."""
    web_result_paths = []
    for i, db_sys_path in enumerate(db_file_paths):
        base_name = os.path.basename(db_sys_path)
        static_filename = f"{prefix}_{i}_{base_name}"
        static_filepath = os.path.join(UPLOAD_FOLDER, static_filename)
        
        try:
            shutil.copyfile(db_sys_path, static_filepath)
            # FIX 1: Convert path separators to forward slashes for the web URL
            web_url = os.path.join(UPLOAD_FOLDER, static_filename).replace(os.path.sep, '/')
            web_result_paths.append(web_url)
        except FileNotFoundError:
            print(f"CRITICAL ERROR: DB file not found at {db_sys_path}")
            web_result_paths.append("static/image_not_found.png")
    return web_result_paths


@app.route("/", methods=["GET", "POST"])
def index():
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
        
        if AE_MODEL_LOADED:
             ae_db_paths = retrieve_similar_ae(q_feat_ae, k=5)
        else:
             print("AE model failed to load. Using CNN result as placeholder for AE.")
             ae_db_paths = cnn_db_paths 

        # 3. Copy retrieved files to static folder and get web URLs
        cnn_web_paths = copy_results_to_static(cnn_db_paths, "cnn")
        ae_web_paths = copy_results_to_static(ae_db_paths, "ae")

        # FIX 2: Convert path separators for the query image URL
        query_image_web_path = filepath.replace(os.path.sep, '/')
        
        return render_template("results.html",
                               query_image=query_image_web_path,
                               cnn_results=cnn_web_paths,
                               ae_results=ae_web_paths)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)