class Aggregator:
    def __init__(self, weights_map=None):
        self.weights_map = weights_map or {}

    def aggregate(self, weights_list):
        import numpy as np
        # Agregación ponderada
        total = sum(self.weights_map.values()) or len(weights_list)
        out = []
        for i in range(len(weights_list[0])):
            acc = sum(self.weights_map.get(cid, 1) * w[i]
                      for cid, w in weights_list.items())
            out.append(acc / total)
        return out
