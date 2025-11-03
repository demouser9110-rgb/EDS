import h5py
import json
from pprint import pprint

f = h5py.File('Emotion_Detection.h5', 'r')

def print_group(name, obj):
    print(name, type(obj))

print('Top-level keys:')
for k in f.keys():
    print('-', k)

# Try reading model config if present
if 'model_config' in f.attrs:
    print('\nModel config found in attrs:')
    mc = f.attrs['model_config']
    if isinstance(mc, bytes):
        mc = mc.decode('utf-8')
    try:
        print(json.loads(mc))
    except Exception:
        print(mc[:1000])

# Check if it's the Keras HDF5 format
if 'model_config' in f.attrs:
    print('\nModel is a full model (has model_config)')
else:
    print('\nNo model_config attribute; listing groups:')
    def visitor(name, node):
        print(name, type(node))
    f.visititems(lambda name, obj: print(name))

f.close()
