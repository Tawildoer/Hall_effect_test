import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

# --- Parameters ---
window = 10
samples = 500  # number of points shown in the plot
dt = 0.02      # time step per frame
accuracy_window = 200  # samples to compute accuracy over

# --- Globals updated by sliders ---
rotor_speed = 2.0   # rad/s
noise_level = 0.02

# --- Hall effect signal generator ---
def hall_effect_output(x, x_offset=0, noise_level=0.01):
    return np.sin(x + x_offset) + np.random.normal(0, noise_level, size=x.shape)

# --- Sensor interpolation ---
def interpolated_sensor_out(hall_1, hall_2, hall_3, window=10):
    S = hall_1
    C = (hall_2 - hall_3) / np.sqrt(3)
    angle = np.arctan2(S, C)
    return angle

# --- Setup figure and axes ---
fig, ax1 = plt.subplots()
plt.subplots_adjust(left=0.1, bottom=0.3)  # more room for sliders and text

x = np.linspace(0, samples * dt, samples)
y1 = np.zeros_like(x)
y2 = np.zeros_like(x)
y3 = np.zeros_like(x)
angle = np.zeros_like(x)

# Left y-axis for hall signals
(line1,) = ax1.plot(x, y1, label="Hall 1")
(line2,) = ax1.plot(x, y2, label="Hall 2")
(line3,) = ax1.plot(x, y3, label="Hall 3")

ax1.set_ylim(-2, 2)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Hall sensor signals")

# Right y-axis for angle
ax2 = ax1.twinx()
(line_angle,) = ax2.plot(x, angle, "k--", label="Angle (deg)")
ax2.set_ylabel("Angle (degrees)")
ax2.set_ylim(-180, 180)

# Combine legends
lines = [line1, line2, line3, line_angle]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="upper right")

# --- Accuracy text box ---
accuracy_text = ax1.text(0.02, 0.9, "", transform=ax1.transAxes, fontsize=12,
                         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

# --- Slider axes ---
ax_speed = plt.axes([0.1, 0.18, 0.65, 0.03])
ax_noise = plt.axes([0.1, 0.12, 0.65, 0.03])

slider_speed = Slider(ax_speed, "Speed", 0.1, 10.0, valinit=rotor_speed, valstep=0.1)
slider_noise = Slider(ax_noise, "Noise", 0.0, 0.5, valinit=noise_level, valstep=0.01)

# --- Slider callbacks ---
def update_speed(val):
    global rotor_speed
    rotor_speed = slider_speed.val

def update_noise(val):
    global noise_level
    noise_level = slider_noise.val

slider_speed.on_changed(update_speed)
slider_noise.on_changed(update_noise)

# --- Animation function ---
time_offset = 0.0
angle_history = []

def animate(frame):
    global time_offset, angle_history
    t = x + time_offset

    # Generate noisy Hall signals
    y1 = hall_effect_output(rotor_speed * t, x_offset=0, noise_level=noise_level)
    y2 = hall_effect_output(rotor_speed * t, x_offset=2*np.pi/3, noise_level=noise_level)
    y3 = hall_effect_output(rotor_speed * t, x_offset=4*np.pi/3, noise_level=noise_level)

    # Calculate interpolated angle (radians)
    angle_rad = interpolated_sensor_out(y1, y2, y3, window=window)

    # Unwrap angle to make continuous
    angle_unwrapped = np.unwrap(angle_rad)

    # Store last accuracy_window samples
    angle_history.extend(angle_unwrapped.tolist())
    if len(angle_history) > accuracy_window:
        angle_history = angle_history[-accuracy_window:]

    # Estimate accuracy = std dev of residuals after removing trend
    if len(angle_history) > 20:
        t_hist = np.arange(len(angle_history))
        coeffs = np.polyfit(t_hist, angle_history, 1)  # linear fit
        trend = np.polyval(coeffs, t_hist)
        residuals = np.array(angle_history) - trend
        resolution = np.std(residuals)  # radians
        resolution_deg = np.degrees(resolution)
        accuracy_text.set_text(f"Angle resolution: {resolution_deg:.3f}°")
    else:
        accuracy_text.set_text("Angle resolution: ...")

    # --- Plot updates ---
    line1.set_ydata(y1)
    line2.set_ydata(y2)
    line3.set_ydata(y3)

    # Convert radians → degrees for plotting
    angle_deg = np.degrees(angle_rad)
    line_angle.set_ydata(angle_deg)

    time_offset += dt
    return line1, line2, line3, line_angle, accuracy_text

ani = FuncAnimation(fig, animate, interval=50, blit=True)
plt.show()
