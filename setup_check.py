#!/usr/bin/env python
"""
Setup and testing script for Dota 2 Prediction System
Validates environment and dependencies
"""

import sys
from pathlib import Path

OK = "[OK]"
FAIL = "[FAIL]"


def check_python_version():
    """Check Python version"""
    print(f"{OK} Checking Python version...", end=" ")
    if sys.version_info >= (3, 9):
        print(f"{OK} Python {sys.version_info.major}.{sys.version_info.minor}")
        return True
    else:
        print(f"{FAIL} Python {sys.version_info.major}.{sys.version_info.minor} (requires 3.9+)")
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print(f"\n{OK} Checking dependencies...")

    required = {
        "pandas": ("pandas", "Data processing"),
        "numpy": ("numpy", "Numerical computing"),
        "xgboost": ("xgboost", "Machine learning model"),
        "scikit-learn": ("sklearn", "ML utilities"),
        "requests": ("requests", "API calls"),
        "streamlit": ("streamlit", "Dashboard UI"),
        "fastapi": ("fastapi", "API framework"),
    }

    missing = []
    for package, (import_name, description) in required.items():
        try:
            __import__(import_name)
            print(f"  {OK} {package:20s} - {description}")
        except ImportError:
            print(f"  {FAIL} {package:20s} - {description}")
            missing.append(package)

    return len(missing) == 0, missing


def check_directories():
    """Check directory structure"""
    print(f"\n{OK} Checking directory structure...")

    required_dirs = [
        "src",
        "src/data",
        "src/models",
        "src/api",
        "src/dashboard",
        "src/utils",
        "data",
        "data/raw",
        "data/processed",
        "models",
        "config",
    ]

    missing = []
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"  {OK} {dir_path}/")
        else:
            print(f"  {FAIL} {dir_path}/")
            missing.append(dir_path)

    return len(missing) == 0


def check_config():
    """Check configuration files"""
    print(f"\n{OK} Checking configuration files...")

    config_file = Path("config/config.yaml")
    if config_file.exists():
        print(f"  {OK} config/config.yaml")
        return True
    else:
        print(f"  {FAIL} config/config.yaml (not found)")
        return False


def test_imports():
    """Test if core modules can be imported"""
    print(f"\n{OK} Testing module imports...")

    modules = [
        ("src.utils.config", "Configuration"),
        ("src.data.opendota_api", "OpenDota API"),
        ("src.models.xgboost_model", "XGBoost Model"),
        ("src.models.features", "Feature Engineering"),
        ("src.dashboard.app", "Dashboard"),
    ]

    all_ok = True
    for module, description in modules:
        try:
            __import__(module)
            print(f"  {OK} {module:35s} - {description}")
        except Exception as e:
            print(f"  {FAIL} {module:35s} - {description}")
            print(f"      Error: {str(e)[:60]}")
            all_ok = False

    return all_ok


def test_api_connection():
    """Test OpenDota API connection"""
    print(f"\n{OK} Testing OpenDota API connection...", end=" ")

    try:
        from src.data.opendota_api import OpenDotaAPI

        api = OpenDotaAPI()
        heroes = api.get_heroes()
        print(f"{OK} Connected ({len(heroes)} heroes loaded)")
        return True
    except Exception as e:
        print(f"{FAIL} Connection failed")
        print(f"  Error: {str(e)[:80]}")
        return False


def main():
    """Run all checks"""

    print("=" * 70)
    print("DOTA 2 PREDICTION SYSTEM - SETUP VERIFICATION")
    print("=" * 70)

    results = {
        "Python Version": check_python_version(),
        "Dependencies": check_dependencies()[0],
        "Directories": check_directories(),
        "Configuration": check_config(),
        "Module Imports": test_imports(),
    }

    # API test is optional (requires internet)
    try:
        results["API Connection"] = test_api_connection()
    except Exception:
        print(f"\n{OK} Skipping API connection test (optional)")

    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    all_passed = all(results.values())

    for check, passed in results.items():
        status = f"{OK} PASS" if passed else f"{FAIL} FAIL"
        print(f"{check:25s} : {status}")

    print("=" * 70)

    if all_passed:
        print(f"\n{OK} All checks passed! Ready to train the model.")
        print("\nNext steps:")
        print("  1. python -m src.models.train")
        print("  2. python -m streamlit run streamlit_app.py")
        return 0
    else:
        print(f"\n{FAIL} Some checks failed. Please fix the issues above.")
        print("\nFor dependencies, run:")
        print("  pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
