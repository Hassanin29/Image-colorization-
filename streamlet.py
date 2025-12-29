import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from skimage.color import rgb2lab, lab2rgb
from skimage import transform
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(
    page_title="Image Colorization App",
    page_icon="🎨",
    layout="wide"
)

# Title and description
st.title("🎨 Image Colorization with Autoencoder")
st.markdown("""
This app uses a deep learning autoencoder model to colorize grayscale images.
Upload a grayscale or color image (it will be converted to grayscale for processing).
""")

# Load model (update path as needed)
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("img-colorization-model.keras")
        return model
    except:
        st.error("Model file 'img-colorization-model.keras' not found!")
        return None

# Load the model
model = load_model()

# Preprocessing function
def preprocess_dataset(images):
    """Preprocess images for the model"""
    # Convert images from RGB to LAB color space
    images_lab = [rgb2lab(image) for image in images]
    images_lab = np.array(images_lab)
    
    # Split into L and AB channels
    X = images_lab[:, :, :, 0]  # L channel
    Y = images_lab[:, :, :, 1:]  # AB channels
    
    # Normalize L channel to [-1, 1]
    X = X / 50 - 1
    X = X.reshape(X.shape + (1,))
    
    # Normalize AB channels to [-1, 1]
    Y = Y / 128
    return X, Y

# Colorization function
def colorize(autoencoder, X):
    """Colorize images using the autoencoder"""
    Y_pred = autoencoder.predict(X, verbose=0)
    
    # Re-transform normalization: change back from [-1, 1] to [-128, 128]
    Y_pred = Y_pred * 128
    
    colorized_images = np.zeros((X.shape[0], 256, 256, 3))
    
    for i in range(X.shape[0]):
        # Re-transform normalization: change back from [-1, 1] to [0, 100]
        l = X[i][:, :, 0] * 50 + 50
        ab = Y_pred[i]
        
        # Combine L and AB channels
        colorized_images[i] = np.concatenate((l[:, :, np.newaxis], ab), axis=2)
        
        # Convert LAB to RGB
        colorized_images[i] = lab2rgb(colorized_images[i])
    
    return colorized_images

# Main prediction function
def predict_colorization(image):
    """Process and colorize an image"""
    if model is None:
        st.error("Model not loaded!")
        return None
    
    try:
        # Convert PIL Image to numpy array
        image_np = np.array(image)
        
        # Resize to 256x256
        image_resized = transform.resize(image_np, (256, 256))
        
        # Preprocess for model
        X, _ = preprocess_dataset([image_resized])
        
        # Predict colorization
        colorized_image = colorize(model, X)
        
        return image_resized, colorized_image[0]
    
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None, None

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    # Upload section
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "png", "jpeg", "bmp"],
        help="Upload a grayscale or color image"
    )
    
    # Example images
    st.subheader("Example Images")
    example_option = st.selectbox(
        "Try an example:",
        ["None", "Example 1", "Example 2", "Example 3"]
    )
    
    # Display info
    st.subheader("About")
    st.info("""
    This model uses:
    - LAB color space processing
    - CNN Autoencoder architecture
    - Trained on 4500+ images
    - Output: 256x256 colorized images
    """)

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.header("Input Image")
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Process image when button is clicked
        if st.button("🚀 Colorize Image", type="primary", use_container_width=True):
            with st.spinner("Colorizing image..."):
                original, colorized = predict_colorization(image)
                
                if original is not None and colorized is not None:
                    with col2:
                        st.header("Colorized Result")
                        
                        # Display colorized image
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
                        
                        # Original (converted to grayscale for display)
                        ax1.imshow(original)
                        ax1.set_title("Original (Grayscale)")
                        ax1.axis('off')
                        
                        # Colorized
                        ax2.imshow(colorized)
                        ax2.set_title("Colorized Result")
                        ax2.axis('off')
                        
                        st.pyplot(fig)
                        
                        # Download button for colorized image
                        from io import BytesIO
                        
                        # Convert colorized image to PIL
                        colorized_pil = Image.fromarray((colorized * 255).astype(np.uint8))
                        
                        # Save to bytes
                        buf = BytesIO()
                        colorized_pil.save(buf, format="PNG")
                        byte_im = buf.getvalue()
                        
                        st.download_button(
                            label="📥 Download Colorized Image",
                            data=byte_im,
                            file_name="colorized_image.png",
                            mime="image/png",
                            use_container_width=True
                        )
    
    elif example_option != "None":
        # Handle example images
        st.info(f"Selected: {example_option}")
        st.warning("Please implement example image loading based on your available examples")
        
    else:
        # Placeholder
        st.info("👈 Upload an image or select an example to get started")
        st.image("https://via.placeholder.com/400x300/CCCCCC/969696?text=Upload+Image", 
                caption="Image preview will appear here")

with col2:
    if uploaded_file is None and example_option == "None":
        st.header("Output Preview")
        st.image("https://via.placeholder.com/400x300/CCCCCC/969696?text=Colorized+Result", 
                caption="Colorized result will appear here")

# Additional features section
st.markdown("---")
st.header("📊 Model Information")

if model is not None:
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.metric("Model Type", "CNN Autoencoder")
    
    with col_info2:
        st.metric("Input Size", "256×256")
    
    with col_info3:
        st.metric("Output", "Colorized RGB")

# Footer
st.markdown("---")
st.caption("Image Colorization App • Built with Streamlit and TensorFlow")

# CSS styling
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
    }
    .stDownloadButton>button {
        width: 100%;
    }
    div[data-testid="stHorizontalBlock"] {
        gap: 2rem;
    }
</style>
""", unsafe_allow_html=True)