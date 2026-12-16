import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a962ab9f4e0b56ee6c76376186d950dcdc0aad21.p', 'rb'))

# Fix: Keras expects `seed` to be an integer (or None), but the pickled data
# contains a seed stored as an array. Convert it to a deterministic integer.
if 'seed' in data and data['seed'] is not None:
    seed = data['seed']
    if not isinstance(seed, int):
        seed_array = np.asarray(seed).ravel()
        if seed_array.size == 0:
            data['seed'] = None
        else:
            data['seed'] = int(abs(int(seed_array[0])))

tensorflow.keras.layers.AlphaDropout(**data)