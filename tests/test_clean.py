from freeassist.kb.clean import clean_text, parse_rt_title, split_tags, unglue_words


def test_html_entities_and_nbsp():
    assert clean_text("a &lt; b &amp; c\xa0d") == "a < b & c d"


def test_missing_text_becomes_empty():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_glued_words_are_split():
    assert unglue_words("abonnement FreeboxVotre offre") == "abonnement Freebox\nVotre offre"
    assert unglue_words("tabletteDepuis") == "tablette\nDepuis"


def test_real_camel_case_words_are_kept():
    for word in ["iPhone", "McAfee", "WiFi", "eSIM", "VoLTE", "FreePlugs", "AirPlay", "MyCANAL"]:
        assert unglue_words(word) == word


def test_steps_go_on_their_own_line_in_article_bodies():
    text = "Étape 1 Allumez votre box Étape 2 Appuyez sur OK"
    assert (
        clean_text(text, article_body=True) == "Étape 1 Allumez votre box\nÉtape 2 Appuyez sur OK"
    )


def test_titles_are_not_split():
    title = "Ma Freebox One reste bloquée sur Étape 2"
    assert clean_text(title) == title


def test_parse_rt_title():
    assert parse_rt_title("📝 RT268 - ADSL Jamais synchro") == ("RT268", "ADSL Jamais synchro")
    assert parse_rt_title("📝  RT242 - Pertes de synchro ?") == ("RT242", "Pertes de synchro ?")
    assert parse_rt_title("📝 [Fixe] Régler une facture") == (None, "[Fixe] Régler une facture")
    assert parse_rt_title("📝Proactivité roaming") == (None, "Proactivité roaming")


def test_split_tags():
    assert split_tags("Freebox Pop, Installation") == ["Freebox Pop", "Installation"]
    assert split_tags(None) == []
