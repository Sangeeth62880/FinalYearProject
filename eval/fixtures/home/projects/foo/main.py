"""Print one line of weather readings."""


def summary(temperature: float, humidity: float) -> str:
    return f"{temperature:.1f} C, {humidity:.0f}% humidity"


if __name__ == "__main__":
    print(summary(21.4, 48))
