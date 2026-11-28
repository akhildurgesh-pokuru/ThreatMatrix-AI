# Feature dictionary

*Generated from `preprocessing/feature_schema.py` (schema `safeurl-lexical-1-5e2ca4b56c`).*

64 lexical features, computed from the **canonical** URL. Example input `https://www.secure-login.example.com:8080/account/verify.php?user=a1&id=%32#top` is analysed as
`secure-login.example.com:8080/account/verify.php?user=a1&id=%32#top`.

* Entropy: `H(s) = -Σ p(c) · log2 p(c)` over the characters of `s`; 0 for an empty string.
* Missing values cannot normally occur (an absent part has length or count 0). Any non-finite value is replaced by the
  training-partition median.
* In addition, one indicator per frequent training TLD (up to 30) plus `tld=other` is appended; the vocabulary is
  fitted on training rows only and saved with the preprocessor.
* HTTPS is **not** a feature: the dataset contains no scheme.
* Suspicious keywords: login, signin, log-in, sign-in, verify, verification, secure, account, update, confirm, password, banking, bank, paypal, wallet, invoice, payment, billing, webscr, authenticate, recover, unlock, suspend, support, bonus, free, gift, prize, admin, client, server.

| feature | group | type | description | definition | example | missing values | used in training | available at inference |
|---|---|---|---|---|---|---|---|---|
| `url_length` | length | int | Total URL length | `len(canonical URL)` | 67 | training median if non-finite | yes | yes |
| `hostname_length` | length | int | Hostname length | `len(host)` | 24 | training median if non-finite | yes | yes |
| `domain_length` | length | int | Registered domain label length | `len(domain label before the public suffix)` | 7 | training median if non-finite | yes | yes |
| `subdomain_length` | length | int | Subdomain length | `len(subdomain)` | 12 | training median if non-finite | yes | yes |
| `tld_length` | length | int | Public suffix length | `len(public suffix)` | 3 | training median if non-finite | yes | yes |
| `path_length` | length | int | Path length | `len(path)` | 19 | training median if non-finite | yes | yes |
| `query_length` | length | int | Query string length | `len(text after ?)` | 14 | training median if non-finite | yes | yes |
| `fragment_length` | length | int | Fragment length | `len(text after #)` | 3 | training median if non-finite | yes | yes |
| `longest_token_length` | length | int | Longest alphanumeric token | `max token length, tokens = [A-Za-z0-9]+` | 7 | training median if non-finite | yes | yes |
| `avg_token_length` | length | float | Average alphanumeric token length | `mean token length` | 4.154 | training median if non-finite | yes | yes |
| `num_letters` | character | int | Alphabetic characters | `count of isalpha()` | 47 | training median if non-finite | yes | yes |
| `num_digits` | character | int | Numeric characters | `count of ASCII digits` | 7 | training median if non-finite | yes | yes |
| `num_uppercase` | character | int | Uppercase characters | `count of isupper()` | 0 | training median if non-finite | yes | yes |
| `num_lowercase` | character | int | Lowercase characters | `count of islower()` | 47 | training median if non-finite | yes | yes |
| `num_special` | character | int | Special characters | `count of non-alphanumeric characters` | 13 | training median if non-finite | yes | yes |
| `num_dots` | character | int | Dots | `count('.')` | 3 | training median if non-finite | yes | yes |
| `num_hyphens` | character | int | Hyphens | `count('-')` | 1 | training median if non-finite | yes | yes |
| `num_underscores` | character | int | Underscores | `count('_')` | 0 | training median if non-finite | yes | yes |
| `num_slashes` | character | int | Slashes | `count('/')` | 2 | training median if non-finite | yes | yes |
| `num_question_marks` | character | int | Question marks | `count('?')` | 1 | training median if non-finite | yes | yes |
| `num_equals` | character | int | Equals signs | `count('=')` | 2 | training median if non-finite | yes | yes |
| `num_at` | character | int | At symbols | `count('@')` | 0 | training median if non-finite | yes | yes |
| `num_percent` | character | int | Percent signs | `count('%')` | 1 | training median if non-finite | yes | yes |
| `num_ampersands` | character | int | Ampersands | `count('&')` | 1 | training median if non-finite | yes | yes |
| `num_hash` | character | int | Hash symbols | `count('#')` | 1 | training median if non-finite | yes | yes |
| `num_semicolons` | character | int | Semicolons | `count(';')` | 0 | training median if non-finite | yes | yes |
| `num_non_ascii` | character | int | Non-ASCII characters | `count of code points > 127` | 0 | training median if non-finite | yes | yes |
| `num_subdomains` | domain | int | Subdomain labels | `number of dot-separated subdomain labels` | 1 | training median if non-finite | yes | yes |
| `host_token_count` | domain | int | Hostname tokens | `number of tokens after splitting the host on . - _` | 4 | training median if non-finite | yes | yes |
| `host_digit_count` | domain | int | Digits in hostname | `count of digits in host` | 0 | training median if non-finite | yes | yes |
| `host_hyphen_count` | domain | int | Hyphens in hostname | `count('-') in host` | 1 | training median if non-finite | yes | yes |
| `host_digit_ratio` | domain | float | Digit ratio of hostname | `digits / hostname length` | 0 | training median if non-finite | yes | yes |
| `longest_host_label` | domain | int | Longest hostname label | `max label length` | 12 | training median if non-finite | yes | yes |
| `is_ip_host` | domain | bool | Hostname is an IP address | `ipaddress.ip_address(host) succeeds` | 0 | training median if non-finite | yes | yes |
| `has_punycode` | domain | bool | Punycode hostname | `any label starts with 'xn--'` | 0 | training median if non-finite | yes | yes |
| `has_port` | domain | bool | Explicit non-default port | `port present and not 80/443` | 1 | training median if non-finite | yes | yes |
| `has_userinfo` | domain | bool | User information before @ | `authority contains '@'` | 0 | training median if non-finite | yes | yes |
| `is_shortener` | domain | bool | Known URL shortener | `registrable domain in a bundled list` | 0 | training median if non-finite | yes | yes |
| `tld_token_in_subdomain_or_path` | domain | bool | A common TLD appears inside the subdomain or path | `regex (^\|[.-])(com\|net\|org)([.-/]\|$) in subdomain or path` | 0 | training median if non-finite | yes | yes |
| `path_depth` | path | int | Path depth | `count('/') in path` | 2 | training median if non-finite | yes | yes |
| `num_path_segments` | path | int | Non-empty path segments | `len([s for s in path.split('/') if s])` | 2 | training median if non-finite | yes | yes |
| `avg_segment_length` | path | float | Average segment length | `mean non-empty segment length` | 8.5 | training median if non-finite | yes | yes |
| `max_segment_length` | path | int | Longest segment | `max non-empty segment length` | 10 | training median if non-finite | yes | yes |
| `path_entropy` | path | float | Path character entropy | `H(path)` | 3.932 | training median if non-finite | yes | yes |
| `has_file_extension` | path | bool | Last segment has a file extension | `last segment matches .[a-z0-9]{1,5}$` | 1 | training median if non-finite | yes | yes |
| `has_executable_extension` | path | bool | Executable or archive extension | `extension in bundled list` | 0 | training median if non-finite | yes | yes |
| `has_script_extension` | path | bool | Server script extension | `extension in php/asp/aspx/jsp/cgi/pl` | 1 | training median if non-finite | yes | yes |
| `num_query_params` | query | int | Query parameters | `number of non-empty parts split on & or ;` | 2 | training median if non-finite | yes | yes |
| `query_entropy` | query | float | Query character entropy | `H(query)` | 3.664 | training median if non-finite | yes | yes |
| `num_encoded_chars` | query | int | Percent-encoded bytes | `count of %[0-9A-Fa-f]{2}` | 1 | training median if non-finite | yes | yes |
| `query_length_ratio` | query | float | Share of URL that is query | `query_length / url_length` | 0.209 | training median if non-finite | yes | yes |
| `url_entropy` | statistical | float | URL character entropy | `H(URL) = -sum p(c) log2 p(c)` | 4.853 | training median if non-finite | yes | yes |
| `host_entropy` | statistical | float | Hostname character entropy | `H(host)` | 3.835 | training median if non-finite | yes | yes |
| `letter_ratio` | statistical | float | Alphabetic ratio | `num_letters / url_length` | 0.7015 | training median if non-finite | yes | yes |
| `digit_ratio` | statistical | float | Digit ratio | `num_digits / url_length` | 0.1045 | training median if non-finite | yes | yes |
| `special_ratio` | statistical | float | Special character ratio | `num_special / url_length` | 0.194 | training median if non-finite | yes | yes |
| `letter_to_digit_ratio` | statistical | float | Letters per digit | `num_letters / (num_digits + 1)` | 5.875 | training median if non-finite | yes | yes |
| `unique_char_ratio` | statistical | float | Unique character ratio | `distinct characters / url_length` | 0.5075 | training median if non-finite | yes | yes |
| `is_long_url` | structural | bool | Long URL | `url_length > 75` | 0 | training median if non-finite | yes | yes |
| `suspicious_keyword_count` | structural | int | Suspicious keyword hits | `number of bundled keywords contained in the URL` | 4 | training median if non-finite | yes | yes |
| `max_char_repeat` | structural | int | Longest run of one character | `max run length` | 2 | training median if non-finite | yes | yes |
| `num_repeated_delimiters` | structural | int | Repeated delimiters | `count of runs of 2+ from . - _ / = & ?` | 0 | training median if non-finite | yes | yes |
| `has_url_encoding` | structural | bool | Uses percent encoding | `num_encoded_chars > 0` | 1 | training median if non-finite | yes | yes |
| `digit_letter_switches` | structural | int | Digit/letter alternations | `adjacent pairs mixing a digit and a letter` | 1 | training median if non-finite | yes | yes |
