import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a962ab9f4e0b56ee6c76376186d950dcdc0aad21.p', 'rb'))
if 'seed' in data and data['seed'] is not None:
    try:
        data['seed'] = int(data['seed'])
    except (TypeError, ValueError):
        seed_val = np.asarray(data['seed'])
        data['seed'] = int(seed_val.sum().item())
tensorflow.keras.layers.AlphaDropout(**data)