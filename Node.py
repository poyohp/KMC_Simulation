class Node:

    def __init__(self, process, rate):
        self.process = process
        self.rate = rate
        self.left = None
        self.right = None
        self.parent = None
        self.subtree_sum = rate
