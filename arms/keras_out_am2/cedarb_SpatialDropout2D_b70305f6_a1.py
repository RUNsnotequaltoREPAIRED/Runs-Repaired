import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))
if isinstance(data.get('rate'), list) and len(data.get('rate')) == 0:
    data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout2D(**data)