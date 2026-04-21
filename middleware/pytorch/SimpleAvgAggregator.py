class Aggregator:
    def __init__(self):
        pass

    def aggregate(self, weights_list):
        import numpy as np
        return [np.mean([w[i] for w in weights_list], axis=0)
                for i in range(len(weights_list[0]))]
