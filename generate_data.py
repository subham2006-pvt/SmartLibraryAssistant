import csv

# List of template topics, genres, and authors to mix dynamically
genres = ["Python Programming", "Machine Learning", "Data Structures", "Web Development", 
          "Cybersecurity", "Cloud Architecture", "Database Systems", "Software Craftsmanship"]
authors = ["Guido van Rossum", "Robert C. Martin", "Jake VanderPlas", "Stuart Russell", 
           "Linus Torvalds", "Martin Fowler", "Andrew Ng", "Donald Knuth"]
statuses = ["AVAILABLE", "AVAILABLE", "CHECKED OUT", "RESERVED"] # Weight heavily toward available

print("🚀 Starting synthetic generation engine for 1,000 library records...")

# 1. GENERATE THE 1,000 RECORD CSV FILE FOR THE FORECASTER DASHBOARD
with open("historical_loans.csv", mode="w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["Title", "BorrowVolume"]) # Header Matrix
    
    for i in range(1, 1001):
        genre = genres[i % len(genres)]
        author = authors[i % len(authors)]
        title = f"Volume {i} - Handbook of {genre} by {author}"
        # Dynamically generate varying baseline metrics for your regression weights
        borrow_volume = (i * 7 + 12) % 101 
        writer.writerow([title, borrow_volume])

# 2. GENERATE THE 1,000 RECORD UNSTRUCTURED TEXT FILE FOR THE VECTOR DATABASE
with open("library_rules.txt", mode="w", encoding="utf-8") as txt_file:
    for i in range(1, 1001):
        genre = genres[i % len(genres)]
        author = authors[i % len(authors)]
        title = f"Volume {i} - Handbook of {genre} by {author}"
        status = statuses[i % len(statuses)]
        room = (i % 5) + 1
        shelf = chr(65 + (i % 6)) # Rotates shelves from A to F
        days = 7 if "Programming" in genre or "Learning" in genre else 14
        
        rule_entry = (
            f"Title: {title} | Author: {author} | Status: {status} | "
            f"Location: Room {room}, Shelf {shelf} ({genre} Dept) | "
            f"Policy: Standard checkout allocation window is limited to {days} days. Late fees accrue at $0.50/day.\n"
        )
        txt_file.write(rule_entry)

print("✅ Data serialization complete! Created 'historical_loans.csv' and 'library_rules.txt' with exactly 1,000 unique index assets.")