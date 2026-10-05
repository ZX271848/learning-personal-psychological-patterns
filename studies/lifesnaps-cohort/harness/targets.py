"""The outcome a LifeSnaps study explains, chosen by PSY_TARGET (default valence). LifeSnaps asks short mood
check-ins about three times a day, each one category (rested/relaxed, tired, neutral, happy, tense/anxious, alert,
sad, rarely anger/fear/surprise). A target is a daily summary of the day's answered check-ins, coded so that a
SMALLER label is the WORSE state; the referee, the pairwise excess and the cards are then the same as for PMData.
Documents and tool texts carry {{placeholders}} that render() fills.
"""
import os

NEGATIVE = {'TENSE/ANXIOUS', 'SAD', 'ANGER', 'FEAR'}
POSITIVE = {'HAPPY', 'RESTED/RELAXED'}

TARGETS = {
    'valence': {'classes': [1, 2, 3], 'noun': 'mood valence', 'question': 'the balance of the day\'s mood check-ins',
                'scale': '1 = more negative than positive check-ins (tense/anxious, sad, anger, fear), 2 = balanced or only neutral, tired, alert '
                         'or surprise, 3 = more positive check-ins (happy, rested/relaxed)',
                'worse': 'more negative mood', 'better': 'more positive mood', 'answer': 'daily valence'},
    'tiredness': {'classes': [1, 2], 'noun': 'tiredness', 'question': 'whether any check-in of the day answered "tired"',
                  'scale': '1 = tired at least once that day, 2 = not tired in any check-in', 'worse': 'tiredness', 'better': 'no tiredness',
                  'answer': 'daily tiredness label'},
    'tension': {'classes': [1, 2], 'noun': 'tension', 'question': 'whether any check-in of the day answered "tense/anxious"',
                'scale': '1 = tense/anxious at least once that day, 2 = never tense/anxious', 'worse': 'tension', 'better': 'no tension',
                'answer': 'daily tension label'},
}
NAME = os.environ.get('PSY_TARGET', 'valence')
if NAME not in TARGETS:
    raise ValueError(f'PSY_TARGET must be one of {sorted(TARGETS)}')
TARGET = TARGETS[NAME]


def day_label(categories):
    """The day's label from its answered check-in categories, or None when nothing usable was answered."""
    cats = [c for c in categories if c]
    if not cats:
        return None
    if NAME == 'tiredness':
        return 1 if 'TIRED' in cats else 2
    if NAME == 'tension':
        return 1 if 'TENSE/ANXIOUS' in cats else 2
    score = sum(1 if c in POSITIVE else -1 if c in NEGATIVE else 0 for c in cats)
    return 1 if score < 0 else 3 if score > 0 else 2


def render(text):
    for key, value in TARGET.items():
        if isinstance(value, str):
            text = text.replace('{{' + key + '}}', value).replace('{{' + key.upper() + '}}', value.upper())
    return text.replace('{{target}}', NAME)


def worse_side(card):
    """The side of a card's cut that carries the worse state."""
    return card.get('worse_side') or card.get('higher_stress_side')
