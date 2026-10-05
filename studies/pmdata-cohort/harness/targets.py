"""The outcome a study explains: one PMSys wellness item, chosen by the environment variable PSY_TARGET (default
stress). Every item is answered on a scale where a SMALLER answer is the WORSE state (checked against the PMSys
questionnaire in public-data/sources/pmdata-questionnaire.png), so the referee, the pairwise excess and the cards
are the same for every target; only the words change. Documents and tool texts carry {{placeholders}} that
render() fills.
"""
import os

TARGETS = {
    'stress': {'field': 'stress', 'classes': [1, 2, 3, 4, 5], 'noun': 'stress', 'question': 'How stressed are you?',
               'scale': '1 = highly stressed .. 5 = very relaxed', 'worse': 'higher stress', 'better': 'lower stress',
               'answer': 'stress answer'},
    'mood': {'field': 'mood', 'classes': [1, 2, 3, 4, 5], 'noun': 'mood', 'question': 'What is your mood?',
             'scale': '1 = very bad mood .. 5 = very good mood', 'worse': 'worse mood', 'better': 'better mood',
             'answer': 'mood answer'},
    'fatigue': {'field': 'fatigue', 'classes': [1, 2, 3, 4, 5], 'noun': 'fatigue', 'question': 'How fatigued do you feel?',
                'scale': '1 = very tired .. 5 = very fresh', 'worse': 'more fatigue', 'better': 'less fatigue',
                'answer': 'fatigue answer'},
    'readiness': {'field': 'readiness', 'classes': list(range(0, 11)), 'noun': 'readiness to train', 'question': 'How ready are you to train?',
                  'scale': '0 = not ready .. 10 = max ready', 'worse': 'lower readiness', 'better': 'higher readiness',
                  'answer': 'readiness answer'},
    'soreness': {'field': 'soreness', 'classes': [1, 2, 3, 4, 5], 'noun': 'muscle soreness', 'question': 'How sore are your muscles?',
                 'scale': '1 = very sore .. 5 = great', 'worse': 'more soreness', 'better': 'less soreness',
                 'answer': 'soreness answer'},
}
NAME = os.environ.get('PSY_TARGET', 'stress')
if NAME not in TARGETS:
    raise ValueError(f'PSY_TARGET must be one of {sorted(TARGETS)}')
TARGET = TARGETS[NAME]


def render(text):
    for key, value in TARGET.items():
        if isinstance(value, str):
            text = text.replace('{{' + key + '}}', value).replace('{{' + key.upper() + '}}', value.upper())
    return text.replace('{{target}}', NAME)


def worse_side(card):
    """The side of a card's cut that carries the worse state (old runs stored it as higher_stress_side)."""
    return card.get('worse_side') or card.get('higher_stress_side')
