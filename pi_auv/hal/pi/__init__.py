"""Placeholders for real Raspberry Pi drivers.

These classes document where real hardware integration goes. Each one
implements the HAL interface but raises :class:`DeviceError` on open until a
real driver (smbus2, pigpio, a Blue Robotics library, ...) is wired in.
"""

from pi_auv.hal.pi.drivers import Bar30DepthSensor, Bno055Imu, GpioLeakSensor, Pca9685Thruster, PingAltimeter, is_raspberry_pi

__all__ = ["Bar30DepthSensor", "Bno055Imu", "GpioLeakSensor", "Pca9685Thruster", "PingAltimeter", "is_raspberry_pi"]
