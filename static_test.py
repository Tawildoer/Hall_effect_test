import numpy as np
import matplotlib.pyplot as plt

noise_level = 0.01
window = 10


def hall_effect_output(x, x_offset=0, noise_level=noise_level):
    return np.sin(x + x_offset) + np.random.normal(loc=0, scale=noise_level, size=x.shape)


def interpolated_sensor_out(hall_1, hall_2, hall_3, window=window):
    rolling_ave = np.array([])
    for i in range(window, len(hall_1)):
        rolling_ave = np.append(rolling_ave, np.mean(hall_1[i-window:i] + hall_2[i-window:i] + hall_3[i-window:i]))
    rolling_ave = np.concatenate((np.zeros(window), rolling_ave))
    distribution = round(np.max(rolling_ave) - np.min(rolling_ave), 3)
    S = hall_1
    C = (hall_2 - hall_3) / np.sqrt(3)
    angle = np.arctan2(S, C)
    return rolling_ave, distribution, angle

def main():
    x = np.linspace(0, 10, 100)
    y1 = hall_effect_output(x)
    y2 = hall_effect_output(x, x_offset=2*np.pi/3, noise_level=0.03)
    y3 = hall_effect_output(x, x_offset=4*np.pi/3, noise_level=0.03)

    rolling_ave, distribution, angle = interpolated_sensor_out(y1, y2, y3, window=window)
    print(distribution)


    plt.plot(x, y1, x, y2, x, y3, x, angle)
    plt.show()


if __name__ == "__main__":
    main()