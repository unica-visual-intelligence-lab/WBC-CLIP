import random

class AvgMeter:
    def __init__(self, name="Metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.avg, self.sum, self.count = [0] * 3

    def update(self, val, count=1):
        self.count += count
        self.sum += val * count
        self.avg = self.sum / self.count

    def __repr__(self):
        text = f"{self.name}: {self.avg:.4f}"
        return text

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group["lr"]
    
def sparse_chain(*strings):
    lista_stringhe = list(strings)
    random.shuffle(lista_stringhe)
    return ''.join(lista_stringhe)

def caps_match(str1, str2):
    if str1 == str2:
        return str1.upper()
    else:
        return str1

def percentage_calc(part, total):
    if total == 0:
        return 0
    return (part / total) * 100