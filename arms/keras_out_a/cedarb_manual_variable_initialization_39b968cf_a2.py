import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))
data = {k: (bool(np.all(v)) if isinstance(v, np.ndarray) else v) for k, v in data.items()}
tensorflow.keras.backend.manual_variable_initialization(**data)