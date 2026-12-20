from src.train_bilstm import make_batches

id_lists = [[2, 4, 3], [6, 2, 7, 5, 3], [2, 5], [4, 3], [7]]
labels   = [2, 1, 0, 2, 1]

for x, y in make_batches(id_lists, labels, batch_size=2):
    print(x)
    print(y)
    print()