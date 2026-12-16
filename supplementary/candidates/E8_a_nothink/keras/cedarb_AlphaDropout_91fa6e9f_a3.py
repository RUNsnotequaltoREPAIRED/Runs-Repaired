import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))
seed = data.get('seed', 0)
if seed is None:
    seed = 0
if isinstance(seed, np.ndarray):
    seed = seed.item() if seed.size == 1 else int(seed.flatten()[0])
tensorflow.random.set_seed(int(seed))
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)