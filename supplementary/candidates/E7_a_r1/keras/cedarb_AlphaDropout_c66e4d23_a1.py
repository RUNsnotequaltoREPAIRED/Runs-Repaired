import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/c66e4d23d6b6b3f5bd2c6e4b4ad1ae79c9a206b0.p', 'rb'))
if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], int):
    seed_arr = np.asarray(data['seed'])
    if seed_arr.size == 1:
        data['seed'] = int(seed_arr.reshape(()))
    else:
        data['seed'] = int(seed_arr.reshape(-1)[0])
tensorflow.keras.layers.AlphaDropout(**data)