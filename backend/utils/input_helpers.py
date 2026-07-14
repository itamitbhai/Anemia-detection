def prompt_age_gender(age=None, gender=None):
    """Fill in age/gender interactively when not supplied via CLI flags."""
    if age is None:
        while True:
            raw = input("Enter subject age (years): ").strip()
            try:
                age = float(raw)
                break
            except ValueError:
                print("Please enter a valid number.")

    if gender is None:
        while True:
            raw = input("Enter subject gender (0 = male, 1 = female): ").strip().lower()
            if raw in ("0", "male", "m"):
                gender = 0
                break
            elif raw in ("1", "female", "f"):
                gender = 1
                break
            else:
                print("Please enter 0/male or 1/female.")

    return age, gender
