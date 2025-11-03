import h5py
import json
import tensorflow as tf
from tensorflow.keras.models import model_from_json

h5_path = 'Emotion_Detection.h5'

with h5py.File(h5_path, 'r') as f:
    mc = f.attrs.get('model_config')
    if mc is None:
        raise SystemExit('No model_config in HDF5')
    if isinstance(mc, bytes):
        mc = mc.decode('utf-8')

print('Loading model from JSON...')
# Try with a mapping for top-level Sequential if deserializer can't find it
try:
    model = model_from_json(mc)
except TypeError as e:
    print('First model_from_json failed:', e)
    print('Retrying with custom_objects mapping for Sequential...')
    model = model_from_json(mc, custom_objects={'Sequential': tf.keras.models.Sequential})
print('Model built from config. Loading weights...')
model.load_weights(h5_path)
print('Weights loaded.')
print(model.summary())

# quick sanity predict with zeros
import numpy as np
x = np.zeros((1,48,48,1), dtype='float32')
try:
    preds = model.predict(x)
    print('predict OK, shape:', preds.shape)
except Exception as e:
    print('predict failed:', e)
    raise
