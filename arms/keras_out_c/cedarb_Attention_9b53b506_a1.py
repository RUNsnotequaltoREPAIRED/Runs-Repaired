import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/9b53b50632c220ccfdd3bdc738c00bd377c58cc8.p', 'rb'))
# Note: 'causal=True' removed (unsupported by this Attention layer); attention is now unmasked, so outputs attend to all timesteps including future ones.
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)