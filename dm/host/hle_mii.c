// Mii service layer (nn::mii::Database). On hardware Database talks to the mii:u service (an IDatabaseService the SDK keeps at Database +0); the host has none and answers as a console with
// no Mii of its own: an empty database.
#include "hle.h"

#define MII_RES_NOT_FOUND 0x87Eu        // nn::mii module 126, description 4

// The object keeps its service pointer at +0, which the constructor zeroes and the destructor releases through its vtable when set; the host never sets it
HLE_FORCE("_ZN2nn3mii8Database10InitializeEv", "mii:u service; the host's database: empty, none of the console's own", Result, h_mii_Init, void *self) {
    (void)self; LOG("mii: Database::Initialize (an empty database, none of the console's own)"); return RES_OK;
}
HLE_FORCE("_ZN2nn3mii8Database8FinalizeEv", "mii:u service; nothing to release", void, h_mii_Fin, void *self) { (void)self; }
HLE_FORCE("_ZNK2nn3mii8Database8GetIndexEPiRKNS0_8CharInfoE", "mii:u service; no Mii is in the database", Result, h_mii_Index, const void *self, int *out, const void *info) {
    (void)self; (void)info; *out = -1; return MII_RES_NOT_FOUND;
}
