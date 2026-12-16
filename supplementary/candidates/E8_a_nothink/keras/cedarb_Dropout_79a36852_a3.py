import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/79a3685230b751a9df7b769569c685fc70c415de.p', 'rb'))
if isinstance(data.get('rate'), (list, tuple, np.ndarray)):
    data['rate'] = float(np.ravel(data['rate'])[0])
tensorflow.keras.layers.Dropout(**data)