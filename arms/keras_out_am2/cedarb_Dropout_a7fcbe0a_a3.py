import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))
data['rate'] = float(np.clip(data['rate'], 0.0, 0.999).flat[0])
tensorflow.keras.layers.Dropout(**data)