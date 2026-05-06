from sklearn.feature_extraction.text import strip_accents_unicode

# This string contains one code point, "LATIN SMALL LETTER N WITH TILDE"
s1 = "\u00f1"

# This string contains two code points, "LATIN SMALL LETTER N" followed by "COMBINING TILDE"
s2 = "n\u0303"

# They are visually identical, as expected
print("s1:", s1.encode('utf-8'))
print("s2:", s2.encode('utf-8'))

# The tilde should be removed from both s1 and s2
print("strip_accents_unicode(s1):", strip_accents_unicode(s1).encode('utf-8'))
print("strip_accents_unicode(s2):", strip_accents_unicode(s2).encode('utf-8'))

# They should now be equal
print("strip_accents_unicode(s1) == strip_accents_unicode(s2):", 
      strip_accents_unicode(s1) == strip_accents_unicode(s2))

print("Script completed successfully, no errors.")
