from flask import Flask, request, jsonify, send_file
import logging
import numpy as np
from PIL import Image
import io
import base64
import tempfile
from cryptography.fernet import Fernet

key = Fernet.generate_key()

#audio imports
import os
import wave
import argparse


import tensorflow as tf
import matplotlib.pyplot as plt

def show_image(arr):
    plt.imshow(np.array(arr, np.int32))
    return plt

custom_object_scope = tf.keras.utils.custom_object_scope

class ConvLayer(tf.keras.layers.Layer):
    def __init__(self, n_layers, filters=50, kernel_size=(3, 3), activation=tf.nn.relu, **kwargs):
        super().__init__(**kwargs)
        self.convs = []
        for conv in range(n_layers):
            self.convs.append(
                tf.keras.layers.Conv2D(filters=filters, kernel_size=kernel_size, activation=activation, padding='same')
            )

    def call(self, input_tensor, training=False):
        x = self.convs[0](input_tensor, training=training)
        for i in range(1, len(self.convs)):
            x = self.convs[i](x, training=training)

        return x

class PrepLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv_layer_4_3x3 = ConvLayer(4, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_layer_4_4x4 = ConvLayer(4, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_layer_4_5x5 = ConvLayer(4, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_1 = tf.keras.layers.Concatenate(axis=3)

        self.conv_1_3x3 = ConvLayer(1, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_1_4x4 = ConvLayer(1, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_1_5x5 = ConvLayer(1, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_2 = tf.keras.layers.Concatenate(axis=3)

    def call(self, input_tensor, training=False):
        prep_input = tf.keras.layers.Rescaling(1./255, input_shape=input_tensor.shape)(input_tensor)
        conv_4_3x3 = self.conv_layer_4_3x3(prep_input, training=training)
        conv_4_4x4 = self.conv_layer_4_4x4(prep_input, training=training)
        conv_4_5x5 = self.conv_layer_4_5x5(prep_input, training=training)

        concat_1 = self.concat_1([conv_4_3x3, conv_4_4x4, conv_4_5x5])

        conv_1_3x3 =  self.conv_1_3x3(concat_1)
        conv_1_4x4 =  self.conv_1_4x4(concat_1)
        conv_1_5x5 =  self.conv_1_5x5(concat_1)

        return self.concat_2([conv_1_3x3, conv_1_4x4, conv_1_5x5])

class HideLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prep_layer = PrepLayer()
        self.concat_1 = tf.keras.layers.Concatenate(axis=3)

        self.conv_layer_4_3x3 = ConvLayer(4, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_layer_4_4x4 = ConvLayer(4, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_layer_4_5x5 = ConvLayer(4, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_2 = tf.keras.layers.Concatenate(axis=3)

        self.conv_1_3x3 = ConvLayer(1, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_1_4x4 = ConvLayer(1, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_1_5x5 = ConvLayer(1, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_3 = tf.keras.layers.Concatenate(axis=3)

        self.conv_1_1x1 = ConvLayer(1, filters=3, kernel_size=(1, 1), activation=tf.nn.relu)

    def call(self, input_tensor, training=False):
        prep_input = input_tensor[0]
        hide_input = tf.keras.layers.Rescaling(1./255, input_shape=input_tensor[1].shape)(input_tensor[1])
        concat_1 = self.concat_1([prep_input, hide_input])

        conv_4_3x3 = self.conv_layer_4_3x3(concat_1, training=training)
        conv_4_4x4 = self.conv_layer_4_4x4(concat_1, training=training)
        conv_4_5x5 = self.conv_layer_4_5x5(concat_1, training=training)

        concat_2 = self.concat_2([conv_4_3x3, conv_4_4x4, conv_4_5x5])

        conv_1_3x3 =  self.conv_1_3x3(concat_2)
        conv_1_4x4 =  self.conv_1_4x4(concat_2)
        conv_1_5x5 =  self.conv_1_5x5(concat_2)

        concat_3 = self.concat_3([conv_1_3x3, conv_1_4x4, conv_1_5x5])

        return self.conv_1_1x1(concat_3)

class RevealLayer(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv_layer_4_3x3 = ConvLayer(4, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_layer_4_4x4 = ConvLayer(4, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_layer_4_5x5 = ConvLayer(4, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_1 = tf.keras.layers.Concatenate(axis=3)

        self.conv_1_3x3 = ConvLayer(1, filters=50, kernel_size=(3, 3), activation=tf.nn.relu)
        self.conv_1_4x4 = ConvLayer(1, filters=50, kernel_size=(4, 4), activation=tf.nn.relu)
        self.conv_1_5x5 = ConvLayer(1, filters=50, kernel_size=(5, 5), activation=tf.nn.relu)

        self.concat_2 = tf.keras.layers.Concatenate(axis=3)

        self.conv_1_1x1 = ConvLayer(1, filters=3, kernel_size=(1, 1), activation=tf.nn.relu)

    def call(self, input_tensor, training=False):

        conv_4_3x3 = self.conv_layer_4_3x3(input_tensor, training=training)
        conv_4_4x4 = self.conv_layer_4_4x4(input_tensor, training=training)
        conv_4_5x5 = self.conv_layer_4_5x5(input_tensor, training=training)

        concat_1 = self.concat_1([conv_4_3x3, conv_4_4x4, conv_4_5x5])

        conv_1_3x3 =  self.conv_1_3x3(concat_1)
        conv_1_4x4 =  self.conv_1_4x4(concat_1)
        conv_1_5x5 =  self.conv_1_5x5(concat_1)

        concat_2 = self.concat_2([conv_1_3x3, conv_1_4x4, conv_1_5x5])

        return self.conv_1_1x1(concat_2)

class StenographyLoss(tf.keras.losses.Loss):
    def __init__(self, beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def call(self, y_true, y_pred):
        beta = tf.constant(self.beta, name='beta')

        secret_true = y_true[0]
        secret_pred = y_pred[0]

        cover_true = y_true[1]
        cover_pred = y_pred[1]

        secret_mse = tf.losses.MSE(secret_true, secret_pred)
        cover_mse = tf.losses.MSE(cover_true, cover_pred)

        return tf.reduce_mean(cover_mse + beta * secret_mse)
# Load your deep steganography model
with custom_object_scope({'PrepLayer': PrepLayer,
                           'HideLayer': HideLayer,
                           'RevealLayer': RevealLayer,
                           'StenographyLoss': StenographyLoss}):
    complete_model = tf.keras.models.load_model('models1/complete_model_pokemon_last.keras')

with custom_object_scope({
                           'RevealLayer': RevealLayer}):
    reveal_model = tf.keras.models.load_model(
        'models1/reveal_model_pokemon_last.keras'
    )
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

@app.route('/process_image', methods=['POST'])
def process_image():
    operation = request.form.get('operation')

    if operation == 'process':
        return process_images()
    elif operation == 'reveal':
        return reveal_images()
    elif operation == 'audiohid':
        return hide_audio()
    elif operation == 'audiorev':
        return rev_audio()
    else:
        return jsonify({"error": "Invalid operation specified"}), 400


@app.route('/process', methods=['POST'])
def process_images():
  try:
    # Get uploaded images
    secret_image_file = request.files['secret_image']
    cover_image_file = request.files['cover_image']

    # Convert to NumPy arrays
    secret_image = np.array(Image.open(io.BytesIO(secret_image_file.read())))
    cover_image = np.array(Image.open(io.BytesIO(cover_image_file.read())))

    Image.fromarray(np.array(cover_image, dtype=np.uint8), 'RGB').save("coverrr.png")
    Image.fromarray(np.array(secret_image, dtype=np.uint8), 'RGB').save("cserovrrr.png")



    # Preprocess images
    #secret_image = preprocess_image(secret_image)
    #cover_image = preprocess_image(cover_image)

    # Use the deep steganography model
    # revealed, cover_with_secret = complete_model.predict(
    #     [np.expand_dims(secret_image, axis=0), np.expand_dims(cover_image, axis=0)]
    # )
    revealed, cover_with_secret = complete_model.predict(
        [np.expand_dims(np.array(secret_image), axis=0), np.expand_dims(np.array(cover_image), axis=0)]
    )

    # Clip values to valid range
    clipped_image = np.clip(cover_with_secret[0], 0, 255)

    # Convert data type (optional rescaling might be needed)
    image_array_uint8 = clipped_image.astype(np.uint8)

    # Save the image with proper format
    Image.fromarray(image_array_uint8, 'RGB').save("./cache/secretwithcover.png")

    inputpath = "./cache/secretwithcover.png"
    outputpath = "./cache/secretwithcover_encrypted.bin"
    decryptimagepath="./cache/secretwithcover_decrypted.png"
    encrypt_image(inputpath,key,outputpath)
    decrypt_image(outputpath,key,decryptimagepath)
    # Clip values to valid range
    clipped_image = np.clip(revealed[0], 0, 255)

    # Convert data type (optional rescaling might be needed)
    image_array_uint8 = clipped_image.astype(np.uint8)

    # Save the image with proper format
    Image.fromarray(image_array_uint8, 'RGB').save("./cache/revealed.png")


    # show_image(cover_with_secret[0]).show()
    # show_image(revealed[0]).show()
    print(str(type(cover_with_secret[0]))  + "helooo----------")


    #Convert predicted images to Base64 encoded strings
    cover_with_secret_bytes = base64.b64encode(
        Image.fromarray(np.uint8(cover_with_secret[0] * 255)).tobytes()
    ).decode('utf-8')
    revealed_secret_bytes = base64.b64encode(
        Image.fromarray(np.uint8(revealed[0] * 255)).tobytes()
    ).decode('utf-8')

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_cover:
            cover_with_secret_image = Image.fromarray(np.uint8(cover_with_secret[0] * 255))
            cover_with_secret_image.save(temp_cover.name)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_revealed:
            revealed_secret_image = Image.fromarray(np.uint8(revealed[0] * 255))
            revealed_secret_image.save(temp_revealed.name)
     # Extract image data from Response objects
    with open(temp_cover.name, 'rb') as f:
            cover_with_secret_bytes = f.read()
    with open(temp_revealed.name, 'rb') as f:
            revealed_secret_bytes = f.read() 

        # Return JSON with image data encoded as Base64
    return jsonify({"cover_with_secret": base64.b64encode(cover_with_secret_bytes).decode('utf-8'),
                        "revealed_secret": base64.b64encode(revealed_secret_bytes).decode('utf-8')})


  except Exception as e:
    # Log the error
        logging.error(f"An error occurred: {str(e)}")

        # Handle errors gracefully (e.g., logging, error message)
        return jsonify({"error": str(e)}), 500


@app.route('/reveal', methods=['POST'])
def reveal_images():
  try:
    # Get uploaded images
    secret_image_file1 = request.files['secret_image']
    secret_image1 = np.array(Image.open(io.BytesIO(secret_image_file1.read())))
    Image.fromarray(np.array(secret_image1, dtype=np.uint8), 'RGB').save("Secret_to_Reaveal.png")

    revealed_by_reveal_model = reveal_model.predict((np.expand_dims(np.array(secret_image1), axis=0)))

    clipped_image = np.clip(revealed_by_reveal_model[0], 0, 255)

    # Convert data type (optional rescaling might be needed)
    image_array_uint8 = clipped_image.astype(np.uint8)

    # Save the image with proper format
    Image.fromarray(image_array_uint8, 'RGB').save("./cache/secret_image_revealed.png")

    return "200"

  except Exception as e:
    # Log the error
        logging.error(f"An error occurred: {str(e)}")

        # Handle errors gracefully (e.g., logging, error message)
        return jsonify({"error": str(e)}), 500



@app.route('/hide_audio', methods=['POST'])
def hide_audio():
    # Get the audio file and secret message from the request
    audio_file = request.files['audio_file']
    secret_message = request.form['hidden_msg']

    # Save the audio file temporarily
    audio_filename = 'temp_audio.wav'
    audio_file.save(audio_filename)

    # Process the audio file and hide the secret message
    output_filename = 'stego_audio.wav'
    em_audio(audio_filename, secret_message, output_filename)

    # Remove the temporary audio file
    os.remove(audio_filename)

    # Return the stego audio file
    return send_file(output_filename, as_attachment=True)



@app.route('/rev_audio', methods=['POST'])
def rev_audio():
    # Get the audio file from the request
    audio_file = request.files['audio_file']

    # Save the audio file temporarily
    audio_filename = 'temp_audio_rev.wav'
    audio_file.save(audio_filename)

    # Extract the secret message from the audio file
    secret_message = ex_msg(audio_filename)

    # Remove the temporary audio file
    os.remove(audio_filename)

    # Return the secret message
    return secret_message


def em_audio(af, string, output):
    print("Please wait...")
    waveaudio = wave.open(af, mode='rb')
    frame_bytes = bytearray(list(waveaudio.readframes(waveaudio.getnframes())))
    string = string + int((len(frame_bytes) - (len(string) * 8 * 8)) / 8) * '#'
    bits = list(map(int, ''.join([bin(ord(i)).lstrip('0b').rjust(8, '0') for i in string])))
    for i, bit in enumerate(bits):
        frame_bytes[i] = (frame_bytes[i] & 254) | bit
    frame_modified = bytes(frame_bytes)
    with wave.open(output, 'wb') as fd:
        fd.setparams(waveaudio.getparams())
        fd.writeframes(frame_modified)
    waveaudio.close()
    print("Done...")


def ex_msg(af):
    print("Please wait...")
    waveaudio = wave.open(af, mode='rb')
    frame_bytes = bytearray(list(waveaudio.readframes(waveaudio.getnframes())))
    extracted = [frame_bytes[i] & 1 for i in range(len(frame_bytes))]
    string = "".join(chr(int("".join(map(str, extracted[i:i+8])), 2)) for i in range(0, len(extracted), 8))
    msg = string.split("###")[0]
    waveaudio.close()
    return msg


def preprocess_image(image):
    image = Image.fromarray(image)
    image = image.convert('RGB')
    image = image.resize((244, 244))  # Assuming the model input size is 64x64
    image = np.array(image)

    # Normalize the pixel values to the range [0, 1]
    image = image / 255.0
    return  image

def encrypt_image(image_path, key, output_path):
    """Encrypts an image using the provided key and saves it to a new file.

    Args:
        image_path (str): Path to the image file to encrypt.
        key (bytes): The encryption key.
        output_path (str): Path to save the encrypted image.
    """

    with open(image_path, 'rb') as image_file:
        image_data = image_file.read()

    fernet = Fernet(key)
    encrypted_data = fernet.encrypt(image_data)

    with open(output_path, 'wb') as output_file:
        output_file.write(encrypted_data)

    print(f"Image encrypted and saved to: {output_path}")

def decrypt_image(image_path, key, output_path):
    """Decrypts an image using the provided key and saves it to a new file.

    Args:
        image_path (str): Path to the encrypted image file.
        key (bytes): The decryption key (must match the encryption key).
        output_path (str): Path to save the decrypted image.
    """

    with open(image_path, 'rb') as image_file:
        encrypted_data = image_file.read()

    fernet = Fernet(key)
    decrypted_data = fernet.decrypt(encrypted_data)

    with open(output_path, 'wb') as output_file:
        output_file.write(decrypted_data)

    print(f"Image decrypted and saved to: {output_path}")

if __name__ == "__main__":
    app.run(debug=True)
