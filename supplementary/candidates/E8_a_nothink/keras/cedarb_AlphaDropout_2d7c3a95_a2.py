import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2d7c3a95fb2ee5c05b2693b1aef88a5133a8ba1f.p', 'rb'))

# Convert numpy scalars to Python floats and drop non-scalar / invalid arguments
import inspect
valid_args = inspect.signature(tensorflow.keras.layers.AlphaDropout.__init__).parameters

clean_data = {}
for k, v in data.items():
    if k not in valid_args:
        continue
    if isinstance(v, np.generic):
        v = v.item()
    clean_data[k] = v

if 'rate' in clean_data:
    clean_data['rate'] = float(clean_data['rate'])

tensorflow.keras.layers.AlphaDropout(**clean_data)