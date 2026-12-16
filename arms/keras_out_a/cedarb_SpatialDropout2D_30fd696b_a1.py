import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))

for key in ('rate', 'seed'):
    if key in data and data[key] is not None:
        val = data[key]
        if isinstance(val, np.ndarray):
            flat = val.ravel()
            if flat.size > 0:
                data[key] = flat[0].item()
        elif isinstance(val, (list, tuple)):
            if len(val) > 0:
                item = val[0]
                if isinstance(item, np.ndarray) and item.size > 0:
                    item = item.ravel()[0].item()
                data[key] = item

if 'rate' in data and isinstance(data['rate'], (int, float, np.floating, np.integer)):
    data['rate'] = float(data['rate'])

tensorflow.keras.layers.SpatialDropout2D(**data)