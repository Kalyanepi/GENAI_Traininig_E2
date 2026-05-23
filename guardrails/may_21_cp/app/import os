import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LANGCHAIN_API_KEY: str = os.getenv("LANGCHAIN_API_KEY", "")
    LANGCHAIN_PROJECT: str = os.getenv(
        "LANGCHAIN_PROJECT",
        "capstone-lab"
    )

    APP_ENV: str = os.getenv(
        "APP_ENV",
        "development"
    )

    APP_PORT: int = int(
        os.getenv("APP_PORT", "8000")
    )

    def validate(self):
        missing = []

        if not self.OPENAI_API_KEY:
            missing.append("OPENAI_API_KEY")

        if not self.LANGCHAIN_API_KEY:
            missing.append("LANGCHAIN_API_KEY")

        if missing:
            raise EnvironmentError(
                f"Missing env vars: {', '.join(missing)}"
            )


settings = Settings()