from flask import Flask, request, jsonify, send_file
import logging
import numpy as np
from PIL import Image
import io
import base64
import tempfile
from cryptography.fernet import Fernet