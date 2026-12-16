import pickle
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/e2597be181bafa4a4c5b3c8e0c3c394f1c63ea9f.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.LSTM(**data)