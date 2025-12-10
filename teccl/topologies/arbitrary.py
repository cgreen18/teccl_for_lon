from teccl.input_data import TopologyParams
from teccl.topologies.topology import Topology


class Arbitrary(Topology):
    def __init__(self, topo_input: TopologyParams):
        super().__init__(topo_input)

    def construct_topology(self, topo_input: TopologyParams):

        speed = 100 / self.chunk_size
        # Each node connection determined by adj_list
        self.capacity = []
        for i in range(self.n_nodes):
            row = []
            # row = [0 for _ in range(self.n_nodes)]
            # for conn in self.adj_list[i]:
            #     row[conn] = speed
            for j in range(self.n_nodes):
                if self.adj_mat[i][j] > 0:
                    row.append(speed)
                else:
                    row.append(0)
            self.capacity.append(row)

        self.alpha = []
        for r in self.capacity:
            row = []
            for i in r:
                if i:
                    row.append(topo_input.alpha[0])
                else:
                    row.append(-1)
            self.alpha.append(row)

    def set_switch_indicies(self) -> None:
        super().set_switch_indicies()
