# database.py
import sqlite3
import os

DB_PATH = 'history.db'

def init_db():
    """Create the history table if it doesn't exist"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT NOT NULL,
            species TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence_species REAL,
            confidence_disease REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()


def save_prediction(image_path, species, disease, confidence_species, confidence_disease):
    """Save a prediction to the database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO predictions (image_path, species, disease, confidence_species, confidence_disease)
        VALUES (?, ?, ?, ?, ?)
    ''', (image_path, species, disease, confidence_species, confidence_disease))
    conn.commit()
    conn.close()



def get_all_predictions():
    """Get all predictions from the database"""
    conn = sqlite3.connect('history.db')
    conn.row_factory = sqlite3.Row  # Allows dict-like access
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM predictions ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]