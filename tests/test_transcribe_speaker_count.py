from transcribe import count_unique_speakers


def test_count_unique_speakers_counts_distinct_labels():
    segments = [
        {"speaker": "SPEAKER_00", "text": "a"},
        {"speaker": "SPEAKER_01", "text": "b"},
        {"speaker": "SPEAKER_00", "text": "c"},
    ]
    assert count_unique_speakers(segments) == 2


def test_count_unique_speakers_empty_list_is_zero():
    assert count_unique_speakers([]) == 0


def test_count_unique_speakers_single_speaker():
    segments = [{"speaker": "SPEAKER_00", "text": "a"},
                {"speaker": "SPEAKER_00", "text": "b"}]
    assert count_unique_speakers(segments) == 1


def test_count_unique_speakers_excludes_unknown():
    """UNKNOWN은 화자를 특정 못 한 구간이지 실제 참석자가 아니므로,
    사용자가 말한 참석자 수와 대조하는 크로스체크에서 실제 화자 수만 세야 한다.
    UNKNOWN을 화자로 잘못 세면, 실제로는 3명만 감지됐는데 UNKNOWN이 하나 더 있어서
    '4명'으로 잘못 집계되어 사용자가 말한 4명과 우연히 일치해버리는 문제가 생긴다."""
    segments = [
        {"speaker": "SPEAKER_00", "text": "a"},
        {"speaker": "SPEAKER_01", "text": "b"},
        {"speaker": "SPEAKER_02", "text": "c"},
        {"speaker": "UNKNOWN", "text": "d"},
    ]
    assert count_unique_speakers(segments) == 3


def test_count_unique_speakers_all_unknown_is_zero():
    segments = [{"speaker": "UNKNOWN", "text": "a"},
                {"speaker": "UNKNOWN", "text": "b"}]
    assert count_unique_speakers(segments) == 0
