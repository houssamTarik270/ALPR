import sqlite3

conn = sqlite3.connect("alpr_system.db")

conn.execute("DELETE FROM users WHERE id=16")

conn.commit()
conn.close()

print("Utilisateur supprimé")