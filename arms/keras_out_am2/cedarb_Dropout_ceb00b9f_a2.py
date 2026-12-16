import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p', 'rb'))
if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
elif hasattr(data.get('rate'), 'item'):
    data['rate'] = float(data['rate'].item())
tensorflow.keras.layers.Dropout(**data)