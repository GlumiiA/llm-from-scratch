import math


def rotate_pair(x, y, angle_rad):
    cos_theta = math.cos(angle_rad)
    sin_theta = math.sin(angle_rad)
    return x * cos_theta - y * sin_theta, x * sin_theta + y * cos_theta


def rotate_head(vector, position):
    x0, x1, x2, x3 = vector
    head_dim = 4
    second_frequency = 10000 ** (-2 / head_dim)
    first_pair = rotate_pair(x0, x1, position)
    second_pair = rotate_pair(x2, x3, position * second_frequency)
    return first_pair + second_pair
