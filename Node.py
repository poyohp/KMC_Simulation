class Node:

    site = 0
    destination = 1

    def __init__(self, process, location, rate):
        self.process = process
        self.location = location
        self.rate = rate
        self.left = None
        self.right = None
        self.parent = None
        self.subtree_sum = rate
