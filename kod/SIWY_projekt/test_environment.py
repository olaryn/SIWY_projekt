import sys

REQUIRED_PYTHON = (3, 11)


def main():
    if sys.version_info < REQUIRED_PYTHON:
        raise TypeError(
            "This project requires Python {}.{}+. "
            "Found: Python {}.{}.{}".format(
                REQUIRED_PYTHON[0],
                REQUIRED_PYTHON[1],
                sys.version_info.major,
                sys.version_info.minor,
                sys.version_info.micro,
            )
        )
    print(
        ">>> Development environment passes all tests! "
        "(Python {}.{}.{})".format(
            sys.version_info.major,
            sys.version_info.minor,
            sys.version_info.micro,
        )
    )


if __name__ == '__main__':
    main()
