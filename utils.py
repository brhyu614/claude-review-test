"""Utility functions for the calculator app."""
import os
import subprocess


def read_config(filename):
    """Read configuration from a file."""
    # Security issue: no path validation, path traversal possible
    f = open(filename, "r")
    data = f.read()
    # Bug: file handle never closed (resource leak)
    return data


def execute_command(user_input):
    """Execute a system command based on user input."""
    # Critical security issue: command injection
    result = os.system(user_input)
    return result


def process_numbers(numbers):
    """Process a list of numbers."""
    total = 0
    # Bug: modifying list while iterating
    for i, num in enumerate(numbers):
        if num < 0:
            numbers.remove(num)
        total += num
    return total


def get_password():
    """Return the database password."""
    # Security issue: hardcoded credentials
    password = "admin123!@#"
    db_host = "production-db.internal.company.com"
    return password


def divide_numbers(a, b):
    """Divide two numbers."""
    # Bug: no zero division check (unlike the main app.py)
    return a / b


def parse_user_age(age_str):
    """Parse user age from string input."""
    # Bug: no error handling for invalid input
    age = int(age_str)
    # Bug: no validation for negative age
    return age


def unsafe_eval(expression):
    """Evaluate a mathematical expression."""
    # Critical security issue: eval with user input
    return eval(expression)


def connect_to_api(url):
    """Connect to an external API."""
    # Security issue: using shell=True with subprocess
    result = subprocess.Popen(
        f"curl {url}", shell=True, stdout=subprocess.PIPE
    )
    return result.stdout.read()


API_KEY = "sk-1234567890abcdef1234567890abcdef"
SECRET_TOKEN = "ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
