import streamlit as st
import requests
from PIL import Image, ImageDraw, ImageFont
from textwrap import wrap
import io
from io import BytesIO
import easyocr
import base64




# Streamlit app
def app():

    def home():

        st.text("""
        This application utilizes deep learning models to perform steganography, 
        the art of hiding secret messages within digital media carriers like images and audio.

        Here's an overview of the supported techniques:

        *  Embeds secret images within cover images in a way that's difficult to detect visually.
        *  Hides secret text messages within cover images, maintaining the image's visual quality.
        *  Encodes secret text messages within audio files, preserving the audio's fidelity.

        Deep learning models enable us to achieve high embedding capacity and robustness against steganalysis techniques.
        """)
        image1home1 = Image.open('Homepageimage1.png').convert('RGB')
        st.image(image1home1, caption=" Working of our model", width=550)
        image1home2 = Image.open('Homepageimage2.png').convert('RGB')
        st.image(image1home2, caption=" Comparion of our model with others", width=550)

        return

    def Forensics():
        st.title("Forensics")
        secret_image1 = st.file_uploader("Upload Secret Image", type=["png", "jpg", "jpeg"])
        if secret_image1 is not None:
            st.image(secret_image1, caption=" Secret Image", width=300)
        else:
            st.warning("Please upload a secret image.")
        process_button = st.button("Reveal the Hidden Images")
        if process_button:
            if secret_image1:
                # Send images to the backend for processing
                secret_bytes1 = secret_image1.getvalue()
                data = {'operation': 'reveal', 'secret_image': secret_bytes1}
                response = requests.post(
                    "http://localhost:5000/process_image",
                    data=data,
                    files={'secret_image': secret_bytes1}
                )
                if response.status_code == 200:
                    
                    # Display images
                    image11 = Image.open('./cache/secret_image_revealed.png').convert('RGB')
                    st.image(image11, caption=" Hidden Secret revealed", width=350)
                else:
                    st.error("Error occurred while processing the images.")

        return

        
    def Communication():
        st.title("Communication")
        secret_type=st.radio("Select Your Secret Input Type",options=["Text","Image"],horizontal=True)
        expected_output=secret_type
        if secret_type=="Text":
            secret_text=st.text_area("Enter Secret Message",max_chars=50)
            if not secret_text == "":
                st.caption("The Entered Secret Text is:")
                st.write(secret_text)
                generated_image=createImage(secret_text)
                secret_image = BytesIO()
                generated_image.save(secret_image, format="PNG")
                secret_image.seek(0)
                if secret_image is not None:
                   print("")
                else:
                    st.warning("Enter a text")
        # Upload secret image
        else:
            secret_image = st.file_uploader("Upload Secret Image", type=["png", "jpg", "jpeg"])
            if secret_image is not None:
                st.image(secret_image, caption=" Secret Image", width=300)
            else:
                st.warning("Please upload a secret image.")
            
        
            # Upload cover image
        cover_image = st.file_uploader("Upload Cover Image", type=["png", "jpg", "jpeg"])
        if cover_image is not None:
            st.image(cover_image, caption="Cover Image with Hidden Secret", width=300)
        else:
            st.warning("Please upload a cover image.")
        process_button1 = st.button("Process Images")
        if process_button1:
            if secret_image and cover_image:
                # Send images to the backend for processing
                secret_bytes = secret_image.getvalue()
                cover_bytes = cover_image.getvalue()
                data = {'operation': 'process', 'secret_image': secret_bytes, 'cover_image': cover_bytes}
                response = requests.post(
                    "http://localhost:5000/process_image",
                    data=data,
                    files={'secret_image': secret_bytes, 'cover_image': cover_bytes}
                    )
                if response.status_code == 200:
                        # Get data from response
                        cover_with_secret_data = response.json()["cover_with_secret"]
                        revealed_secret_data = response.json()["revealed_secret"]
                        # Display images
                        image1 = Image.open('./cache/secretwithcover.png').convert('RGB')
                        image2 = Image.open('./cache/revealed.png').convert('RGB')
                        image3 = Image.open('./cache/secretwithcover_decrypted.png').convert('RGB')
                        st.image(image1, caption="Cover Image with Hidden Secret", width=350)
                        st.image(image3, caption="Encrypted Cover Image with Hidden Secret", width=350)
                        if expected_output=="Text":
                            reader = easyocr.Reader(['en'])
                            result = reader.readtext('./cache/revealed.png')
                            finalstr=""
                            # Print the OCR result
                            for detection in result:
                                finalstr+=detection[1]+" "
                            st.caption("The Revealed Text is:")
                            st.write(finalstr)
                        else:
                            st.image(image2, caption="Secret Image Reveled", width=350)
                else:
                        st.error("Error occurred while processing the images.")

            return
    def createImage(secret_text):
        font_path = r'C:\Users\mmuda\OneDrive\Desktop\Final_year_project\deep-steganography\Tahoma-Font\Tahoma Regular font.ttf'
        font_size = 15
        font_color = (0, 0, 0)  # Black
        sentence=secret_text
        # Image settings
        image_size = (224, 224)
        background_color = (255, 255, 255)  # White

        # Load the font
        font = ImageFont.truetype(font_path, font_size)
        # Create a new image with the background color
        secret_image = Image.new('RGB', image_size, background_color)
        draw = ImageDraw.Draw(secret_image)
        max_width = image_size[0] - 20  # Leave some padding on the sides

    # Split the sentence into lines that can fit within the maximum width
        lines = []
        for line in wrap(sentence, width=max_width // font.getlength('a')):
            lines.extend(draw.textbbox((0, 0), line, font=font))

                # Calculate the height of the text
        ascent, descent = font.getmetrics()
        text_height = lines[3] + descent

            # Calculate the text position to center it on the image
        text_x = 10  # Adjust the x position as needed
        text_y = (image_size[1] - text_height) // 2

        # Draw the text on the image
        line_y = text_y
        for line in wrap(sentence, width=max_width // font.getlength('a')):
            draw.text((text_x, line_y), line, font=font, fill=font_color)
            line_y += font.getmask(line).getbbox()[3] + descent

                # Save the image
        
        
        return secret_image


        

    def Audio():
        st.title("Audio")
        audiofile = st.file_uploader("Upload Audio wav", type=["wav"])
        if audiofile is not None:
            st.audio(audiofile, format='audio/wav')
        else:
            st.warning("Please upload a Audio file.")
        secret_message = st.text_input("Enter your secret message")

        if st.button("Hide Message"):
            if audiofile is not None and secret_message:
                audio_bytes = audiofile.getvalue()
                data = {'operation': 'audiohid', 'audio_file': audio_bytes, 'hidden_msg': secret_message}
                response = requests.post(
                    "http://localhost:5000/process_image",
                    data=data,
                    files={'audio_file': audio_bytes}
                    )
                if response.status_code == 200:
                    stego_audio = response.content
                    st.success("Secret message hidden successfully!")
                    st.audio(stego_audio, format='audio/wav')
                else:
                    st.error("Error occurred while hiding the message.")
            else:
                st.warning("Please upload an audio file and enter a secret message.")

        return
    
    def Audio_reveal():
        st.title("Audio Secret Message revealing")
        audiofile1 = st.file_uploader("Upload Audio wav", type=["wav"])
        if audiofile1 is not None:
            st.audio(audiofile1, format='audio/wav')
        else:
            st.warning("Please upload a Audio file.")

        if st.button("Extract Hidden Message"):
            if audiofile1 is not None:
                audio_bytes1 = audiofile1.getvalue()
                data = {'operation': 'audiorev', 'audio_file': audio_bytes1}
                response = requests.post(
                    "http://localhost:5000/process_image",
                    data=data,
                    files={'audio_file': audio_bytes1}
                    )
                if response.status_code == 200:
                    secret_message = response.text
                    st.success("Secret message revealed successfully!")
                    st.write(f"Secret Message: {secret_message}")
                else:
                    st.error("Error occurred while revealing the message.")
            else:
                st.warning("Please upload a stego audio file.")
        return

    

    
    st.title("Deep Steganography")




    st.sidebar.title('Our AI Stego models')

    options = st.sidebar.radio('What you want to seek', options=['Home','Communication','Forensics',  'Audio Stegonography', 'Audio Revealing' ])
    # Navigation options
    if options == 'Home':
        home()
    elif options == 'Forensics':
        Forensics()
    elif options == 'Communication':
        Communication()
    elif options == 'Audio Stegonography':
        Audio()
    elif options == 'Audio Revealing':
        Audio_reveal()
    
    
    

# Function to handle button clicks (not needed with link_button)
# def handle_button_click(button_text):
#     # Not required as link_button handles navigation
#     pass

# Create a container to hold the buttons horizontally with some spacing
   

# Add some optional styling (adjust as needed)
# Define the CSS style (adjust as needed)
    css_style = """
    <style>
    .stlink_Button {
        background-color: #4CAF50; /* Green */
        border: none;
        color: white;
        padding: 15px 32px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 5px;
    }

    .stlink_Button:hover {
        background-color: #45A049; /* Green hover effect */
    }
    </style>
    """

    # Apply the CSS style using `st.markdown` with `unsafe_allow_html=True`
    st.markdown(css_style, unsafe_allow_html=True)
            
    


if __name__ == "__main__":
    app()

    