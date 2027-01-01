"""Country, continent and region names, for yes/no location checks (a place is in one country, not two)."""
COUNTRIES = set("""Afghanistan Albania Algeria Andorra Angola Argentina Armenia Australia Austria Azerbaijan Bahamas Bahrain
Bangladesh Barbados Belarus Belgium Belize Benin Bhutan Bolivia Botswana Brazil Brunei Bulgaria Burundi Cambodia Cameroon
Canada Chad Chile China Colombia Comoros Croatia Cuba Cyprus Czechia Denmark Djibouti Dominica Ecuador Egypt Eritrea Estonia
Eswatini Ethiopia Fiji Finland France Gabon Gambia Georgia Germany Ghana Greece Grenada Guatemala Guinea Guyana Haiti
Honduras Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy Jamaica Japan Jordan Kazakhstan Kenya Kiribati Kosovo
Kuwait Kyrgyzstan Laos Latvia Lebanon Lesotho Liberia Libya Liechtenstein Lithuania Luxembourg Madagascar Malawi Malaysia
Maldives Mali Malta Mauritania Mauritius Mexico Micronesia Moldova Monaco Mongolia Montenegro Morocco Mozambique Myanmar
Namibia Nauru Nepal Netherlands Nicaragua Niger Nigeria Norway Oman Pakistan Palau Palestine Panama Paraguay Peru Philippines
Poland Portugal Qatar Romania Russia Rwanda Samoa Senegal Serbia Seychelles Singapore Slovakia Slovenia Somalia Spain Sudan
Suriname Sweden Switzerland Syria Taiwan Tajikistan Tanzania Thailand Togo Tonga Tunisia Turkey Turkmenistan Tuvalu Uganda
Ukraine Uruguay Uzbekistan Vanuatu Venezuela Vietnam Yemen Zambia Zimbabwe England Scotland Wales""".split()) | {
    "United States", "United Kingdom", "New Zealand", "South Africa", "South Korea", "North Korea", "Saudi Arabia",
    "Sri Lanka", "Costa Rica", "El Salvador", "Dominican Republic", "Czech Republic", "Ivory Coast", "Papua New Guinea",
    "Sierra Leone", "Bosnia and Herzegovina", "North Macedonia", "United Arab Emirates", "East Timor", "Vatican City",
    "Northern Ireland", "Burkina Faso", "Cape Verde", "Equatorial Guinea", "Solomon Islands", "Marshall Islands",
    "Trinidad and Tobago", "San Marino", "South Sudan", "Central African Republic"}
CONTINENTS = {"Africa", "Asia", "Europe", "North America", "South America", "Central America", "Oceania", "Antarctica",
              "Australia", "Middle East", "Caribbean", "Scandinavia", "Southeast Asia", "East Asia", "West Africa",
              "East Africa", "Latin America"}
