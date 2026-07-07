import math
import datetime

class ThreatEngine:
    def __init__(self, demo_mode=False):
        self.demo_mode = demo_mode
        self.distance_threshold = 150 # pixels threshold to be considered "surrounded"

    def analyze(self, tracked_persons_with_gender):
        """
        tracked_persons_with_gender: list of dicts:
        [{'id': 1, 'bbox': [x1, y1, x2, y2], 'gender': 'Male'/'Female'/'Unknown'}, ...]
        """
        try:
            return self._analyze(tracked_persons_with_gender)
        except Exception:
            return {
                'threat_score': 0, 'alerts': [], 'crowd_density': 'Low',
                'counts': {'total': 0, 'men': 0, 'women': 0, 'unknown': 0},
                'surrounded_women_ids': [], 'surrounding_men_ids': [], 'danger_connections': []
            }

    def _analyze(self, tracked_persons_with_gender):
        men = []
        women = []
        unknowns = []

        for p in tracked_persons_with_gender:
            if p['gender'] == 'Male':
                men.append(p)
            elif p['gender'] == 'Female':
                women.append(p)
            else:
                unknowns.append(p)

        total_persons = len(tracked_persons_with_gender)
        
        # Crowd Density
        if total_persons <= 5:
            crowd_density = 'Low'
            crowd_score = 0
        elif 6 <= total_persons <= 15:
            crowd_density = 'Medium'
            crowd_score = 30
        else:
            crowd_density = 'High'
            crowd_score = 60

        alerts = []
        threat_score = crowd_score
        surrounded_women_ids = []
        surrounding_men_ids = []
        danger_connections = []
        
        # Current Hour
        current_hour = datetime.datetime.now().hour
        is_night = current_hour >= 20 or current_hour < 6 or self.demo_mode

        # Lone Woman Detection
        if len(women) == 1 and crowd_density == 'Low':
            alerts.append("Lone Woman Detected")
            threat_score = max(threat_score, 40)

        # Woman Surrounded by Men
        for woman in women:
            wx = (woman['bbox'][0] + woman['bbox'][2]) / 2
            wy = (woman['bbox'][1] + woman['bbox'][3]) / 2
            
            close_men = []
            for man in men:
                mx = (man['bbox'][0] + man['bbox'][2]) / 2
                my = (man['bbox'][1] + man['bbox'][3]) / 2
                dist = math.hypot(wx - mx, wy - my)
                
                if dist < self.distance_threshold:
                    close_men.append(man)
            
            if len(close_men) >= 3:
                alerts.append("🚨 WOMAN SURROUNDED BY MEN")
                threat_score = max(threat_score, 80)
                surrounded_women_ids.append(woman['id'])
                for man in close_men:
                    surrounding_men_ids.append(man['id'])
                    danger_connections.append((woman['id'], man['id']))

        # Cap score at 100
        threat_score = min(100, threat_score)

        return {
            'threat_score': threat_score,
            'alerts': list(set(alerts)),
            'crowd_density': crowd_density,
            'surrounded_women_ids': list(set(surrounded_women_ids)),
            'surrounding_men_ids': list(set(surrounding_men_ids)),
            'danger_connections': danger_connections,
            'counts': {
                'total': total_persons,
                'men': len(men),
                'women': len(women),
                'unknown': len(unknowns)
            }
        }
