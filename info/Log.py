class Log:

    @staticmethod
    def divider(char: str = '-', size: int = 80) -> None:
        print(char * size)

    @staticmethod
    def info(message: str, flag: str='Info') -> None:
        print(message if flag is None else f"{flag}: {message}")

    @staticmethod
    def success(message: str, flag: str='Success') -> None:
        print(message if flag is None else f"{flag}: {message}")

    @staticmethod
    def fail(message: str, flag: str='Fail') -> None:
        print(message if flag is None else f"{flag}: {message}")

    @staticmethod
    def break_line() -> None:
        print()
