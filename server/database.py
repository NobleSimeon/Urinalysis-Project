import sqlite3
import json
import config
from datetime import datetime

class Database:
    def __init__(self):
        self.db_path = config.DB_PATH
        self._init_db()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Allows accessing columns by name
        return conn

    def _init_db(self):
        """Creates the tables if they don't exist."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        # 1. Records Table (History)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                role TEXT,
                diagnosis_med TEXT,
                diagnosis_lay TEXT,
                full_results TEXT,
                image_filename TEXT,
                ref_chart_filename TEXT
            )
        ''')

        # 2. Settings Table (User Profile)
        # We use a key-value structure for flexibility
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')
        
        # Insert default profile if not exists
        cursor.execute('INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)', ("user_name", "User"))
        cursor.execute('INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)', ("user_avatar", ""))
        
        conn.commit()
        conn.close()
        print(f"--- Database initialized at {self.db_path} ---")

    # --- HISTORY METHODS ---
    def save_record(self, data, image_filename, ref_filename):
        """Saves a new analysis result."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        full_results_json = json.dumps(data.get('full_results', {}))
        timestamp = datetime.now().isoformat()
        
        cursor.execute('''
            INSERT INTO records 
            (timestamp, role, diagnosis_med, diagnosis_lay, full_results, image_filename, ref_chart_filename)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            timestamp,
            data.get('role', 'LAYMAN'),
            data['diagnosis'].get('advice_medical', ''),
            data['diagnosis'].get('advice_layman', ''),
            full_results_json,
            image_filename,
            ref_filename
        ))
        
        conn.commit()
        conn.close()
        print(f"Record Saved: {timestamp}")

    def get_history(self, role):
        """Fetches history filtered by role."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM records WHERE role = ? ORDER BY id DESC LIMIT 50
        ''', (role,))
        
        rows = cursor.fetchall()
        results = []
        
        for row in rows:
            results.append({
                "id": row['id'],
                "timestamp": row['timestamp'],
                "diagnosis": {
                    "advice_medical": row['diagnosis_med'],
                    "advice_layman": row['diagnosis_lay']
                },
                "full_results": json.loads(row['full_results']),
                "image": row['image_filename'],
                "reference_chart": row['ref_chart_filename']
            })
            
        conn.close()
        return results

    # --- PROFILE METHODS (NEW) ---
    def get_profile(self):
        """Fetches current user name and avatar filename."""
        conn = self._get_conn()
        cursor = conn.cursor()
        cursor.execute('SELECT key, value FROM settings')
        rows = cursor.fetchall()
        
        profile = {"name": "User", "avatar": ""}
        for row in rows:
            if row['key'] == 'user_name': profile['name'] = row['value']
            if row['key'] == 'user_avatar': profile['avatar'] = row['value']
            
        conn.close()
        return profile

    def update_profile(self, name, avatar_filename=None):
        """Updates name and optionally the avatar."""
        conn = self._get_conn()
        cursor = conn.cursor()
        
        if name:
            cursor.execute('REPLACE INTO settings (key, value) VALUES (?, ?)', ("user_name", name))
        
        if avatar_filename:
            cursor.execute('REPLACE INTO settings (key, value) VALUES (?, ?)', ("user_avatar", avatar_filename))
            
        conn.commit()
        conn.close()

