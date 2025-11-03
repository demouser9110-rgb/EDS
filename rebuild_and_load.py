import h5py, json
from tensorflow.keras import layers as L
from tensorflow.keras.models import Sequential
import tensorflow as tf

h5_path = 'Emotion_Detection.h5'
with h5py.File(h5_path, 'r') as f:
    mc = f.attrs.get('model_config')
    if isinstance(mc, bytes):
        mc = mc.decode('utf-8')
    model_dict = json.loads(mc)

layers_cfg = model_dict['config']['layers']

model = Sequential(name=model_dict['config'].get('name','reconstructed'))
first = True
for layer in layers_cfg:
    cls = layer['class_name']
    cfg = layer['config']
    name = cfg.get('name')
    if cls == 'Conv2D':
        params = dict(filters=cfg['filters'], kernel_size=tuple(cfg['kernel_size']), strides=tuple(cfg.get('strides',(1,1))), padding=cfg.get('padding','valid'), data_format=cfg.get('data_format',None), dilation_rate=tuple(cfg.get('dilation_rate',(1,1))), use_bias=cfg.get('use_bias',True), name=name)
        # activation may be linear, actual activation may be a separate Activation layer
        if first:
            # set input_shape to (48,48,1)
            params['input_shape'] = (48,48,1)
            first = False
        model.add(L.Conv2D(**params))
    elif cls == 'Activation':
        act = cfg.get('activation')
        model.add(L.Activation(act, name=name))
    elif cls == 'BatchNormalization':
        model.add(L.BatchNormalization(name=name))
    elif cls == 'MaxPooling2D':
        pool_size = tuple(cfg.get('pool_size',(2,2)))
        model.add(L.MaxPooling2D(pool_size=pool_size, name=name))
    elif cls == 'Dropout':
        model.add(L.Dropout(rate=cfg.get('rate',0.5), name=name))
    elif cls == 'Flatten':
        model.add(L.Flatten(name=name))
    elif cls == 'Dense':
        units = cfg.get('units')
        model.add(L.Dense(units, name=name))
    else:
        print('Warning: Unsupported layer', cls, '— adding as passthrough')

print('Reconstructed model summary:')
print(model.summary())

# load weights
try:
    model.load_weights(h5_path)
    print('Weights loaded successfully')
except Exception as e:
    print('Failed to load weights:', e)
    raise

# test predict
import numpy as np
x = np.zeros((1,48,48,1), dtype='float32')
try:
    p = model.predict(x)
    print('Predict ok, output shape', p.shape)
except Exception as e:
    print('Predict failed:', e)
    raise
