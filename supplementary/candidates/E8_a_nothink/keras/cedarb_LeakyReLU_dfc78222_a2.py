import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))

data = {k: (abs(float(v)) if k in ('alpha', 'negative_slope') and v is not None else v) for k, v in data.items()}
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
data = {k: v for k, v in data.items() if v is not None}

tensorflow.keras.layers.LeakyReLU(**data)
print("LeakyReLU layer created successfully")