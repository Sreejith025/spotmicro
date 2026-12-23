SERVO_CHANNELS = {
    "front_left": {
        "hip": 0,
        "knee": 1,
        "ankle": 2,
    },
    "front_right": {
        "hip": 3,
        "knee": 4,
        "ankle": 5,
    },
    "rear_left": {
        "hip": 6,
        "knee": 7,
        "ankle": 8,
    },
    "rear_right": {
        "hip": 9,
        "knee": 10,
        "ankle": 11,
    },
}

# Centralized I2C Bus Configuration (Software I2C Bus 3 via i2c-gpio overlay)
# dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=16,i2c_gpio_scl=20
I2C_BUS = 3
I2C_SDA_GPIO = 16
I2C_SCL_GPIO = 20
I2C_DEVICE_PATH = f"/dev/i2c-{I2C_BUS}"

# I2C Device Addresses
PCA9685_ADDRESS = 0x40
PCA9685_ALL_CALL_ADDRESS = 0x70
BNO055_ADDRESS = 0x28
BNO055_ALTERNATE_ADDRESS = 0x29
BNO055_ADDRESSES = (BNO055_ADDRESS, BNO055_ALTERNATE_ADDRESS)

SERVO_FREQUENCY = 50

# Stage 3: Verified 4-servo subset (2 mechanical legs on CH0-CH3)
ACTIVE_SERVO_CHANNELS = (0, 1, 2, 3)

# Conservative mechanical limits (do NOT assume 0 and 180 deg are safe)
SERVO_MIN_SAFE_ANGLE = 45.0
SERVO_MAX_SAFE_ANGLE = 135.0
SERVO_NEUTRAL_ANGLE = 90.0

# Predefined conservative static test poses for high-level dashboard commands (CH0-CH3 only)
COMMAND_TEST_POSES = {
    "FORWARD": {0: 105.0, 1: 75.0, 2: 105.0, 3: 75.0},
    "BACKWARD": {0: 75.0, 1: 105.0, 2: 75.0, 3: 105.0},
    "TURN_LEFT": {0: 75.0, 1: 75.0, 2: 105.0, 3: 105.0},
    "TURN_RIGHT": {0: 105.0, 1: 105.0, 2: 75.0, 3: 75.0},
}

# Confirmed Four-Direction HC-SR04 Ultrasonic Sensor BCM GPIO Mapping
ULTRASONIC_PINS = {
    "front": {"connector": "J7", "trig": 23, "echo": 24},
    "rear": {"connector": "J8", "trig": 5, "echo": 6},
    "left": {"connector": "J9", "trig": 17, "echo": 27},
    "right": {"connector": "J10", "trig": 22, "echo": 26},
}
ULTRASONIC_MIN_DISTANCE_CM = 2.0
ULTRASONIC_MAX_DISTANCE_CM = 400.0
ULTRASONIC_DEFAULT_THRESHOLD_CM = 30.0
